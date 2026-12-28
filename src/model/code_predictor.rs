use crate::cuda::ops;
use crate::cuda::{reset_l2_persisting_window_raw, CudaRuntime, Q8SoaMatrix};
use crate::gguf::GgufFile;
use crate::philox::philox_uniform_one;
use anyhow::Result;
use cudarc::driver::{sys as cuda_sys, CudaContext, CudaGraph, CudaSlice, CudaStream, DevicePtr};
use half::f16;
use std::sync::Arc;

pub struct CodePredLayer {
    pub attn_norm: CudaSlice<f32>,
    pub attn_q: Q8SoaMatrix,
    pub attn_k: Q8SoaMatrix,
    pub attn_v: Q8SoaMatrix,
    pub attn_output: Q8SoaMatrix,
    pub attn_q_norm: CudaSlice<f32>,
    pub attn_k_norm: CudaSlice<f32>,
    pub ffn_norm: CudaSlice<f32>,
    pub ffn_gate: Q8SoaMatrix,
    pub ffn_up: Q8SoaMatrix,
    pub ffn_down: Q8SoaMatrix,
}

pub struct CodePredictorModel {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub n_head_q: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub num_acoustic: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub max_seq_len: usize,

    pub mtp_proj_w: Option<Q8SoaMatrix>,
    pub mtp_proj_b: Option<CudaSlice<f32>>,
    pub output_norm: CudaSlice<f32>,
    pub codec_embds: Vec<Q8SoaMatrix>,
    pub lm_heads: Vec<Q8SoaMatrix>,
    pub layers: Vec<CodePredLayer>,

    // Contiguous L2-pinned weight arena (for desktop GPUs with large L2 caches).
    pub l2_arena: Option<CudaSlice<u8>>,
    l2_arena_base: u64,
    pub l2_pinned_bytes: usize,
    pub l2_persisted_bytes: usize,
    l2_cleanup_ctx: Option<(Arc<CudaContext>, Arc<CudaStream>)>,

    // Local F16 KV cache per layer: [n_head_kv, max_seq_len, head_dim]
    pub k_cache: Vec<CudaSlice<f16>>,
    pub v_cache: Vec<CudaSlice<f16>>,

    // Fixed device buffers for zero-H2D single-sync CUDA Graph capture (c0 + c1..c15)
    pub d_codes: CudaSlice<i32>,
    d_u: CudaSlice<f32>,
    d_u0: CudaSlice<f32>,
    d_seed: CudaSlice<u64>,
    d_talker_params4: CudaSlice<f32>,
    d_params: CudaSlice<f32>,
    d_seen_mask: CudaSlice<u8>,
    cp_graph: Option<CudaGraph>,
    cp_predict_graph: Option<CudaGraph>,
    captured_bridge_ptr: u64,
    captured_predict_bridge_ptr: u64,
    captured_logits_ptr: u64,
    captured_step_ptr: u64,

    // Precomputed NEOX RoPE tables: [max_seq_len, head_dim / 2]
    d_rope_cos: CudaSlice<f32>,
    d_rope_sin: CudaSlice<f32>,

    // Reusable buffers for T=2 prefill and T=1 decode
    d_x2: CudaSlice<f32>,
    d_q2: CudaSlice<f32>,
    d_k2: CudaSlice<f32>,
    d_v2: CudaSlice<f32>,
    d_attn2: CudaSlice<f32>,

    d_x1: CudaSlice<f32>,
    d_q1: CudaSlice<f32>,
    d_k1: CudaSlice<f32>,
    d_v1: CudaSlice<f32>,
    d_attn1: CudaSlice<f32>,
    d_logits: CudaSlice<f32>,
}

impl CodePredictorModel {
    pub fn load(rt: &CudaRuntime, gf: &GgufFile) -> Result<Self> {
        let hidden_size = gf.get_u32("qwen3-tts.code_pred.embedding_length")? as usize;
        let intermediate_size = gf.get_u32("qwen3-tts.code_pred.feed_forward_length")? as usize;
        let num_layers = gf.get_u32("qwen3-tts.code_pred.block_count")? as usize;
        let n_head_q = gf.get_u32("qwen3-tts.code_pred.attention.head_count")? as usize;
        let n_head_kv = gf.get_u32("qwen3-tts.code_pred.attention.head_count_kv")? as usize;
        let head_dim = gf.get_u32("qwen3-tts.code_pred.attention.key_length")? as usize;
        let vocab_size = gf.get_u32("qwen3-tts.code_pred.vocab_size")? as usize;
        let num_code_groups = gf.get_u32("qwen3-tts.num_code_groups")? as usize;
        let num_acoustic = num_code_groups - 1;
        let rope_theta = gf.get_f32("qwen3-tts.code_pred.rope.freq_base")?;
        let rms_eps = gf.get_f32("qwen3-tts.code_pred.attention.layer_norm_rms_epsilon")?;
        let max_seq_len = num_code_groups.max(16);

        let mtp_proj_w = if gf.has_tensor("code_pred.mtp_proj.weight") {
            Some(rt.load_linear_q8(gf, "code_pred.mtp_proj.weight")?)
        } else {
            None
        };
        let mtp_proj_b = if gf.has_tensor("code_pred.mtp_proj.bias") {
            Some(rt.upload_gguf_f32(gf, "code_pred.mtp_proj.bias")?)
        } else {
            None
        };
        let output_norm = rt.upload_gguf_f32(gf, "code_pred.output_norm.weight")?;

        let mut codec_embds = Vec::with_capacity(num_acoustic);
        let mut lm_heads = Vec::with_capacity(num_acoustic);
        for g in 0..num_acoustic {
            codec_embds.push(rt.load_linear_q8(gf, &format!("code_pred.codec_embd.{g}.weight"))?);
            lm_heads.push(rt.load_linear_q8(gf, &format!("code_pred.lm_head.{g}.weight"))?);
        }

        let tensor_soa_bytes = |name: &str| -> Result<usize> {
            let info = gf.tensor_info(name)?;
            let (qb, db) = Q8SoaMatrix::aligned_soa_bytes(info.dims[1], info.dims[0]);
            Ok(qb + db)
        };

        let mut remaining_budget = rt.code_pred_l2_pin_budget();
        let mut pin_plan = Vec::with_capacity(num_layers);
        let mut total_pinned_bytes = 0usize;
        for l in 0..num_layers {
            let p = format!("code_pred.blk.{l}");
            let qkv_bytes = tensor_soa_bytes(&format!("{p}.attn_q.weight"))?
                + tensor_soa_bytes(&format!("{p}.attn_k.weight"))?
                + tensor_soa_bytes(&format!("{p}.attn_v.weight"))?;
            let o_bytes = tensor_soa_bytes(&format!("{p}.attn_output.weight"))?;
            let glu_bytes = tensor_soa_bytes(&format!("{p}.ffn_gate.weight"))?
                + tensor_soa_bytes(&format!("{p}.ffn_up.weight"))?;
            let down_bytes = tensor_soa_bytes(&format!("{p}.ffn_down.weight"))?;

            let pin_qkv = qkv_bytes <= remaining_budget;
            if pin_qkv {
                remaining_budget -= qkv_bytes;
                total_pinned_bytes += qkv_bytes;
            }
            let pin_o = o_bytes <= remaining_budget;
            if pin_o {
                remaining_budget -= o_bytes;
                total_pinned_bytes += o_bytes;
            }
            let pin_glu = glu_bytes <= remaining_budget;
            if pin_glu {
                remaining_budget -= glu_bytes;
                total_pinned_bytes += glu_bytes;
            }
            let pin_down = down_bytes <= remaining_budget;
            if pin_down {
                remaining_budget -= down_bytes;
                total_pinned_bytes += down_bytes;
            }
            pin_plan.push((pin_qkv, pin_o, pin_glu, pin_down));
        }

        let (l2_arena, arena_base) = if total_pinned_bytes > 0 {
            let arena = rt.stream.alloc_zeros::<u8>(total_pinned_bytes)?;
            let ptr = {
                let (p, _g) = arena.device_ptr(&rt.stream);
                p
            };
            (Some(arena), ptr)
        } else {
            (None, 0)
        };
        let mut arena_off = 0usize;

        let mut layers = Vec::with_capacity(num_layers);
        let mut k_cache = Vec::with_capacity(num_layers);
        let mut v_cache = Vec::with_capacity(num_layers);
        let kv_elems = n_head_kv * max_seq_len * head_dim;

        for l in 0..num_layers {
            let p = format!("code_pred.blk.{l}");
            let (pin_qkv, pin_o, pin_glu, pin_down) = pin_plan[l];
            let load_w = |name: &str, pin: bool, off: &mut usize| -> Result<Q8SoaMatrix> {
                if pin {
                    rt.load_linear_q8_into_arena(gf, name, arena_base, off, total_pinned_bytes)
                } else {
                    rt.load_linear_q8(gf, name)
                }
            };
            layers.push(CodePredLayer {
                attn_norm: rt.upload_gguf_f32(gf, &format!("{p}.attn_norm.weight"))?,
                attn_q: load_w(&format!("{p}.attn_q.weight"), pin_qkv, &mut arena_off)?,
                attn_k: load_w(&format!("{p}.attn_k.weight"), pin_qkv, &mut arena_off)?,
                attn_v: load_w(&format!("{p}.attn_v.weight"), pin_qkv, &mut arena_off)?,
                attn_output: load_w(&format!("{p}.attn_output.weight"), pin_o, &mut arena_off)?,
                attn_q_norm: rt.upload_gguf_f32(gf, &format!("{p}.attn_q_norm.weight"))?,
                attn_k_norm: rt.upload_gguf_f32(gf, &format!("{p}.attn_k_norm.weight"))?,
                ffn_norm: rt.upload_gguf_f32(gf, &format!("{p}.ffn_norm.weight"))?,
                ffn_gate: load_w(&format!("{p}.ffn_gate.weight"), pin_glu, &mut arena_off)?,
                ffn_up: load_w(&format!("{p}.ffn_up.weight"), pin_glu, &mut arena_off)?,
                ffn_down: load_w(&format!("{p}.ffn_down.weight"), pin_down, &mut arena_off)?,
            });
            k_cache.push(rt.stream.alloc_zeros::<f16>(kv_elems)?);
            v_cache.push(rt.stream.alloc_zeros::<f16>(kv_elems)?);
        }

        let l2_persisted_bytes = if total_pinned_bytes > 0 {
            rt.configure_l2_persisting_window(arena_base, total_pinned_bytes)
        } else {
            0
        };
        let l2_cleanup_ctx = if l2_persisted_bytes > 0 {
            Some((Arc::clone(&rt.ctx), Arc::clone(&rt.stream)))
        } else {
            None
        };

        let q_dim = n_head_q * head_dim;
        let kv_dim = n_head_kv * head_dim;
        let half_d = head_dim / 2;
        let mut rope_cos_h = vec![0.0f32; max_seq_len * half_d];
        let mut rope_sin_h = vec![0.0f32; max_seq_len * half_d];
        for pos in 0..max_seq_len {
            for d in 0..half_d {
                let freq = rope_theta.powf(-2.0 * (d as f32) / (head_dim as f32));
                let angle = (pos as f32) * freq;
                rope_cos_h[pos * half_d + d] = angle.cos();
                rope_sin_h[pos * half_d + d] = angle.sin();
            }
        }
        let d_rope_cos = rt.upload_f32(&rope_cos_h)?;
        let d_rope_sin = rt.upload_f32(&rope_sin_h)?;

        Ok(Self {
            hidden_size,
            intermediate_size,
            num_layers,
            n_head_q,
            n_head_kv,
            head_dim,
            vocab_size,
            num_acoustic,
            rope_theta,
            rms_eps,
            max_seq_len,
            mtp_proj_w,
            mtp_proj_b,
            output_norm,
            codec_embds,
            lm_heads,
            layers,
            l2_arena,
            l2_arena_base: arena_base,
            l2_pinned_bytes: total_pinned_bytes,
            l2_persisted_bytes,
            l2_cleanup_ctx,
            k_cache,
            v_cache,
            d_codes: rt.stream.alloc_zeros::<i32>(num_code_groups)?,
            d_u: rt.stream.alloc_zeros::<f32>(num_acoustic)?,
            d_u0: rt.stream.alloc_zeros::<f32>(1)?,
            d_seed: rt.stream.alloc_zeros::<u64>(1)?,
            d_talker_params4: rt.stream.alloc_zeros::<f32>(4)?,
            d_params: rt.stream.alloc_zeros::<f32>(3)?,
            d_seen_mask: rt.stream.alloc_zeros::<u8>(3072)?,
            cp_graph: None,
            cp_predict_graph: None,
            captured_bridge_ptr: 0,
            captured_predict_bridge_ptr: 0,
            captured_logits_ptr: 0,
            captured_step_ptr: 0,
            d_rope_cos,
            d_rope_sin,
            d_x2: rt.stream.alloc_zeros::<f32>(2 * hidden_size)?,
            d_q2: rt.stream.alloc_zeros::<f32>(2 * q_dim)?,
            d_k2: rt.stream.alloc_zeros::<f32>(2 * kv_dim)?,
            d_v2: rt.stream.alloc_zeros::<f32>(2 * kv_dim)?,
            d_attn2: rt.stream.alloc_zeros::<f32>(2 * q_dim)?,
            d_x1: rt.stream.alloc_zeros::<f32>(hidden_size)?,
            d_q1: rt.stream.alloc_zeros::<f32>(q_dim)?,
            d_k1: rt.stream.alloc_zeros::<f32>(kv_dim)?,
            d_v1: rt.stream.alloc_zeros::<f32>(kv_dim)?,
            d_attn1: rt.stream.alloc_zeros::<f32>(q_dim)?,
            d_logits: rt.stream.alloc_zeros::<f32>(vocab_size)?,
        })
    }

    fn record_predict_frame(
        &mut self,
        rt: &mut CudaRuntime,
        hidden_bridge: &CudaSlice<f32>,
        talker_codec_embd: &Q8SoaMatrix,
    ) -> Result<()> {
        let hidden = self.hidden_size;
        let q_dim = self.n_head_q * self.head_dim;
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();

        // Build T=2 prefill input: [mtp_proj(hidden_bridge), talker_codec_embd(d_codes[0])]
        if let Some(ref proj_w) = self.mtp_proj_w {
            ops::quantize_into_scratch(rt, hidden_bridge, proj_w.ncols, 1)?;
            ops::gemv_q8_soa_from_q8_1(
                rt,
                proj_w,
                self.mtp_proj_b.as_ref(),
                &mut self.d_x1,
                1,
            )?;
            let mut row0 = self.d_x2.slice_mut(0..hidden);
            rt.stream.memcpy_dtod(&self.d_x1, &mut row0)?;
        } else {
            let mut row0 = self.d_x2.slice_mut(0..hidden);
            rt.stream.memcpy_dtod(hidden_bridge, &mut row0)?;
        }
        {
            let c0_view = self.d_codes.slice(0..1);
            ops::embed_gather_q8_soa_indirect(rt, talker_codec_embd, &c0_view, &mut self.d_x1)?;
            let mut row1 = self.d_x2.slice_mut(hidden..2 * hidden);
            rt.stream.memcpy_dtod(&self.d_x1, &mut row1)?;
        }

        // Step g = 0: T = 2 prefill with fused QKV, residual add, and SwiGLU+Q8 SoA
        for l in 0..self.num_layers {
            let layer = &self.layers[l];
            ops::rms_norm_quantize_q8_1_into_scratch(
                rt,
                &self.d_x2,
                &layer.attn_norm,
                2,
                hidden,
                self.rms_eps,
            )?;
            ops::gemv_q8_soa_qkv_n2_from_q8_1(
                rt,
                &layer.attn_q,
                &layer.attn_k,
                &layer.attn_v,
                &mut self.d_q2,
                &mut self.d_k2,
                &mut self.d_v2,
            )?;
            ops::qk_norm_rope_neox_f32(
                rt,
                &mut self.d_q2,
                &mut self.d_k2,
                Some(&layer.attn_q_norm),
                Some(&layer.attn_k_norm),
                2,
                self.n_head_q,
                self.n_head_kv,
                self.head_dim,
                0,
                self.rope_theta,
                self.rms_eps,
            )?;
            ops::kv_cache_write_f16(
                rt,
                &self.d_k2,
                &self.d_v2,
                &mut self.k_cache[l],
                &mut self.v_cache[l],
                2,
                self.n_head_kv,
                self.head_dim,
                0,
                self.max_seq_len,
            )?;
            ops::gqa_attention_prefill_f16kv(
                rt,
                &self.d_q2,
                &self.k_cache[l],
                &self.v_cache[l],
                &mut self.d_attn2,
                2,
                self.n_head_q,
                self.n_head_kv,
                0,
                self.max_seq_len,
                scale,
            )?;
            ops::quantize_into_scratch(rt, &self.d_attn2, q_dim, 2)?;
            ops::gemv_q8_soa_n2_add_from_q8_1(rt, &layer.attn_output, &mut self.d_x2)?;

            ops::rms_norm_quantize_q8_1_into_scratch(
                rt,
                &self.d_x2,
                &layer.ffn_norm,
                2,
                hidden,
                self.rms_eps,
            )?;
            ops::gemv_q8_soa_glu_q8_soa_n2_to_b(rt, &layer.ffn_gate, &layer.ffn_up)?;
            ops::gemv_q8_soa_n2_add_from_q8_1_b(rt, &layer.ffn_down, &mut self.d_x2)?;
        }

        // Row 1 -> fused RMSNorm+Q8 SoA -> lm_head[0] -> on-GPU sample -> d_codes[1]
        let row1 = self.d_x2.slice(hidden..2 * hidden);
        rt.stream.memcpy_dtod(&row1, &mut self.d_x1)?;
        ops::rms_norm_quantize_q8_1_into_scratch(
            rt,
            &self.d_x1,
            &self.output_norm,
            1,
            hidden,
            self.rms_eps,
        )?;
        ops::gemv_q8_soa_from_q8_1(rt, &self.lm_heads[0], None, &mut self.d_logits, 1)?;
        {
            let u_view = self.d_u.slice(0..1);
            let mut dst_view = self.d_codes.slice_mut(1..2);
            ops::sample_top_kp_f32_v2048(
                rt,
                &self.d_logits,
                &u_view,
                &self.d_params,
                &mut dst_view,
                self.vocab_size,
            )?;
        }

        // Steps g = 1..15 (predicting c2..c15) — fully fused + sampled on GPU!
        for g in 1..self.num_acoustic {
            let pos = g + 1;
            let seq_len = pos + 1;

            {
                let prev_view = self.d_codes.slice(g..g + 1);
                ops::embed_gather_q8_soa_indirect(
                    rt,
                    &self.codec_embds[g - 1],
                    &prev_view,
                    &mut self.d_x1,
                )?;
            }

            for l in 0..self.num_layers {
                let layer = &self.layers[l];
                ops::rms_norm_quantize_q8_1_into_scratch(
                    rt,
                    &self.d_x1,
                    &layer.attn_norm,
                    1,
                    hidden,
                    self.rms_eps,
                )?;
                ops::gemv_q8_soa_qkv_n1_from_q8_1(
                    rt,
                    &layer.attn_q,
                    &layer.attn_k,
                    &layer.attn_v,
                    &mut self.d_q1,
                    &mut self.d_k1,
                    &mut self.d_v1,
                )?;
                if self.head_dim == 128 && self.n_head_q == 2 * self.n_head_kv {
                    ops::cp_qk_rope_attn_q8_soa_f16kv(
                        rt,
                        &self.d_q1,
                        &self.d_k1,
                        &self.d_v1,
                        &layer.attn_q_norm,
                        &layer.attn_k_norm,
                        &self.d_rope_cos,
                        &self.d_rope_sin,
                        &mut self.k_cache[l],
                        &mut self.v_cache[l],
                        self.n_head_kv,
                        pos,
                        self.max_seq_len,
                        scale,
                        self.rms_eps,
                    )?;
                } else {
                    ops::qk_norm_rope_kv_write_decode_f16(
                        rt,
                        &mut self.d_q1,
                        &self.d_k1,
                        &self.d_v1,
                        &layer.attn_q_norm,
                        &layer.attn_k_norm,
                        &mut self.k_cache[l],
                        &mut self.v_cache[l],
                        self.n_head_q,
                        self.n_head_kv,
                        self.head_dim,
                        None,
                        pos,
                        self.max_seq_len,
                        self.rope_theta,
                        self.rms_eps,
                    )?;
                    ops::gqa_attention_decode_f16kv_ptr(
                        rt,
                        &self.d_q1,
                        &self.k_cache[l],
                        &self.v_cache[l],
                        &mut self.d_attn1,
                        self.n_head_q,
                        self.n_head_kv,
                        None,
                        seq_len,
                        self.max_seq_len,
                        scale,
                    )?;
                    ops::quantize_into_scratch(rt, &self.d_attn1, q_dim, 1)?;
                }
                ops::gemv_q8_soa_n1_add_from_q8_1(rt, &layer.attn_output, &mut self.d_x1)?;

                ops::rms_norm_quantize_q8_1_into_scratch(
                    rt,
                    &self.d_x1,
                    &layer.ffn_norm,
                    1,
                    hidden,
                    self.rms_eps,
                )?;
                ops::gemv_q8_soa_glu_q8_soa_n1_to_b(rt, &layer.ffn_gate, &layer.ffn_up)?;
                ops::gemv_q8_soa_n1_add_from_q8_1_b(rt, &layer.ffn_down, &mut self.d_x1)?;
            }

            ops::rms_norm_quantize_q8_1_into_scratch(
                rt,
                &self.d_x1,
                &self.output_norm,
                1,
                hidden,
                self.rms_eps,
            )?;
            ops::gemv_q8_soa_from_q8_1(rt, &self.lm_heads[g], None, &mut self.d_logits, 1)?;
            {
                let u_view = self.d_u.slice(g..g + 1);
                let mut dst_view = self.d_codes.slice_mut(g + 1..g + 2);
                ops::sample_top_kp_f32_v2048(
                    rt,
                    &self.d_logits,
                    &u_view,
                    &self.d_params,
                    &mut dst_view,
                    self.vocab_size,
                )?;
            }
        }
        Ok(())
    }

    /// Upload per-utterance sampling parameters & seed once and clear `d_seen_mask`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_utterance(
        &mut self,
        rt: &CudaRuntime,
        seed: u64,
        talker_temp: f32,
        talker_top_k: usize,
        talker_top_p: f32,
        rep_pen: f32,
        subtk_temp: f32,
        subtk_top_k: usize,
        subtk_top_p: f32,
        talker_vocab: usize,
    ) -> Result<()> {
        if self.d_seen_mask.len() < talker_vocab {
            self.d_seen_mask = rt.stream.alloc_zeros::<u8>(talker_vocab)?;
            self.cp_graph = None;
        } else {
            rt.stream.memset_zeros(&mut self.d_seen_mask)?;
        }
        rt.stream.memcpy_htod(&[seed], &mut self.d_seed)?;
        let t_params = [talker_temp, talker_top_k as f32, talker_top_p, rep_pen];
        rt.stream.memcpy_htod(&t_params, &mut self.d_talker_params4)?;
        let s_params = [subtk_temp, subtk_top_k as f32, subtk_top_p];
        rt.stream.memcpy_htod(&s_params, &mut self.d_params)?;
        Ok(())
    }

    /// Zero-H2D single-sync fused frame graph:
    ///   fill_philox_uniforms_16 -> sample_talker_c0_f32 -> 15-step CodePredictor -> 64B D2H.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_c0_and_predict_frame(
        &mut self,
        rt: &mut CudaRuntime,
        talker_logits: &CudaSlice<f32>,
        hidden_bridge: &CudaSlice<f32>,
        step_ptr: &CudaSlice<i32>,
        talker_codec_embd: &Q8SoaMatrix,
        talker_vocab: usize,
        eos_id: i32,
    ) -> Result<[i32; 16]> {
        let bridge_ptr = {
            let (p, _g) = hidden_bridge.device_ptr(&rt.stream);
            p
        };
        let logits_ptr = {
            let (p, _g) = talker_logits.device_ptr(&rt.stream);
            p
        };
        let s_ptr = {
            let (p, _g) = step_ptr.device_ptr(&rt.stream);
            p
        };
        if self.cp_graph.is_none()
            || self.captured_bridge_ptr != bridge_ptr
            || self.captured_logits_ptr != logits_ptr
            || self.captured_step_ptr != s_ptr
        {
            let max_dim = self
                .intermediate_size
                .max(self.n_head_q * self.head_dim)
                .max(self.hidden_size)
                .max(self.mtp_proj_w.as_ref().map(|w| w.ncols).unwrap_or(0));
            rt.ensure_q8_1_scratch(2, max_dim)?;
            if self.l2_pinned_bytes > 0 && self.l2_arena_base != 0 {
                rt.configure_l2_persisting_window(self.l2_arena_base, self.l2_pinned_bytes);
            }
            rt.stream
                .begin_capture(cuda_sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let res = (|| -> Result<()> {
                ops::fill_philox_uniforms_16(
                    rt,
                    &self.d_seed,
                    step_ptr,
                    &mut self.d_u0,
                    &mut self.d_u,
                )?;
                {
                    let mut c0_dst = self.d_codes.slice_mut(0..1);
                    ops::sample_talker_c0_f32(
                        rt,
                        talker_logits,
                        &self.d_u0,
                        &self.d_talker_params4,
                        &mut self.d_seen_mask,
                        &mut c0_dst,
                        talker_vocab,
                        talker_vocab - 1024,
                        eos_id,
                    )?;
                }
                self.record_predict_frame(rt, hidden_bridge, talker_codec_embd)
            })();
            let graph = rt
                .stream
                .end_capture(cuda_sys::CUgraphInstantiate_flags(0))?;
            res?;
            if let Some(ref g) = graph {
                if self.l2_pinned_bytes > 0 && self.l2_arena_base != 0 {
                    let p = rt.apply_l2_persisting_to_graph(g, self.l2_arena_base, self.l2_pinned_bytes);
                    self.l2_persisted_bytes = p;
                    if p > 0 && self.l2_cleanup_ctx.is_none() {
                        self.l2_cleanup_ctx = Some((Arc::clone(&rt.ctx), Arc::clone(&rt.stream)));
                    }
                }
                g.upload()?;
            }
            self.cp_graph = graph;
            self.captured_bridge_ptr = bridge_ptr;
            self.captured_logits_ptr = logits_ptr;
            self.captured_step_ptr = s_ptr;
        }

        self.cp_graph
            .as_ref()
            .expect("cp_graph captured")
            .launch()?;

        let out_vec = rt.stream.clone_dtoh(&self.d_codes)?;
        let mut codes = [0i32; 16];
        codes[..out_vec.len()].copy_from_slice(&out_vec);
        Ok(codes)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn predict_frame(
        &mut self,
        rt: &mut CudaRuntime,
        hidden_bridge: &CudaSlice<f32>,
        talker_codec_embd: &Q8SoaMatrix,
        c0: i32,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        seed: u64,
        subseq_base: u64,
    ) -> Result<[i32; 16]> {
        // Precompute 15 Philox uniforms on host (~1 us)
        let mut u_host = [0.0f32; 15];
        for g in 0..self.num_acoustic {
            u_host[g] = philox_uniform_one(seed, subseq_base + 1 + (g as u64), 0);
        }
        let params_host = [temperature, top_k as f32, top_p];

        {
            let mut c0_view = self.d_codes.slice_mut(0..1);
            rt.stream.memcpy_htod(&[c0], &mut c0_view)?;
        }
        rt.stream.memcpy_htod(&u_host[..self.num_acoustic], &mut self.d_u)?;
        rt.stream.memcpy_htod(&params_host, &mut self.d_params)?;

        let bridge_ptr = {
            let (p, _g) = hidden_bridge.device_ptr(&rt.stream);
            p
        };
        if self.cp_predict_graph.is_none() || self.captured_predict_bridge_ptr != bridge_ptr {
            let max_dim = self
                .intermediate_size
                .max(self.n_head_q * self.head_dim)
                .max(self.hidden_size)
                .max(self.mtp_proj_w.as_ref().map(|w| w.ncols).unwrap_or(0));
            rt.ensure_q8_1_scratch(2, max_dim)?;
            if self.l2_pinned_bytes > 0 && self.l2_arena_base != 0 {
                rt.configure_l2_persisting_window(self.l2_arena_base, self.l2_pinned_bytes);
            }
            rt.stream
                .begin_capture(cuda_sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let res = self.record_predict_frame(rt, hidden_bridge, talker_codec_embd);
            let graph = rt
                .stream
                .end_capture(cuda_sys::CUgraphInstantiate_flags(0))?;
            res?;
            if let Some(ref g) = graph {
                if self.l2_pinned_bytes > 0 && self.l2_arena_base != 0 {
                    let p = rt.apply_l2_persisting_to_graph(g, self.l2_arena_base, self.l2_pinned_bytes);
                    self.l2_persisted_bytes = p;
                    if p > 0 && self.l2_cleanup_ctx.is_none() {
                        self.l2_cleanup_ctx = Some((Arc::clone(&rt.ctx), Arc::clone(&rt.stream)));
                    }
                }
                g.upload()?;
            }
            self.cp_predict_graph = graph;
            self.captured_predict_bridge_ptr = bridge_ptr;
        }

        self.cp_predict_graph
            .as_ref()
            .expect("cp_predict_graph captured")
            .launch()?;

        let out_vec = rt.stream.clone_dtoh(&self.d_codes)?;
        let mut codes = [0i32; 16];
        codes[..out_vec.len()].copy_from_slice(&out_vec);
        Ok(codes)
    }
}

impl Drop for CodePredictorModel {
    fn drop(&mut self) {
        if self.l2_persisted_bytes > 0 {
            if let Some((ctx, stream)) = self.l2_cleanup_ctx.take() {
                reset_l2_persisting_window_raw(&ctx, &stream);
            }
        }
    }
}
