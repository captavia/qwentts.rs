use crate::cuda::ops;
use crate::cuda::{CudaRuntime, Q8SoaMatrix};
use crate::gguf::GgufFile;
use anyhow::Result;
use cudarc::driver::{sys as cuda_sys, CudaGraph, CudaSlice, DevicePtr};
use half::f16;

#[derive(Debug, Clone)]
pub struct CodecSpecials {
    pub pad_id: i32,
    pub bos_id: i32,
    pub eos_id: i32,
    pub think_id: i32,
    pub nothink_id: i32,
    pub think_bos_id: i32,
    pub think_eos_id: i32,
}

#[derive(Debug, Clone)]
pub struct TextSpecials {
    pub im_start_id: i32,
    pub im_end_id: i32,
    pub tts_pad_id: i32,
    pub tts_bos_id: i32,
    pub tts_eos_id: i32,
}

#[derive(Debug, Clone)]
pub struct LanguageEntry {
    pub name: String,
    pub id: i32,
}

#[derive(Debug, Clone)]
pub struct SpeakerEntry {
    pub name: String,
    pub id: i32,
    pub dialect: String,
}

#[derive(Debug, Clone)]
pub struct GenerationDefaults {
    pub do_sample: bool,
    pub top_k: usize,
    pub top_p: f32,
    pub temperature: f32,
    pub repetition_penalty: f32,
    pub subtalker_do_sample: bool,
    pub subtalker_top_k: usize,
    pub subtalker_top_p: f32,
    pub subtalker_temperature: f32,
    pub max_new_tokens: usize,
}

pub struct TalkerLayer {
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

#[derive(Debug, Clone)]
pub struct PromptCache {
    pub tts_bos_emb: Vec<f32>,
    pub tts_eos_emb: Vec<f32>,
    pub tts_pad_emb: Vec<f32>,
    pub codec_pad_emb: Vec<f32>,
    pub codec_bos_emb: Vec<f32>,
}

pub struct TalkerModel {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub n_head_q: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub text_hidden_size: usize,
    pub num_code_groups: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub max_seq_len: usize,
    pub model_type: String,
    pub model_size: String,

    pub codec_specials: CodecSpecials,
    pub text_specials: TextSpecials,
    pub languages: Vec<LanguageEntry>,
    pub speakers: Vec<SpeakerEntry>,
    pub gen_defaults: GenerationDefaults,
    pub prompt_cache: Option<PromptCache>,

    pub codec_embd: Q8SoaMatrix,
    pub codec_head: Q8SoaMatrix,
    pub output_norm: CudaSlice<f32>,
    pub text_proj_fc1_w: Q8SoaMatrix,
    pub text_proj_fc1_b: CudaSlice<f32>,
    pub text_proj_fc2_w: Q8SoaMatrix,
    pub text_proj_fc2_b: CudaSlice<f32>,
    pub layers: Vec<TalkerLayer>,

    // F16 KV cache per layer: [n_head_kv, max_seq_len, head_dim]
    pub k_cache: Vec<CudaSlice<f16>>,
    pub v_cache: Vec<CudaSlice<f16>>,
    pub kv_len: usize,

    // Hidden bridge [hidden_size] passed to CodePredictor
    pub hidden_bridge: CudaSlice<f32>,

    // Fixed device buffers for CUDA Graph decode replay
    d_pos: CudaSlice<i32>,
    d_prev_codes: CudaSlice<i32>,
    d_overlay: CudaSlice<f32>,
    d_embed_qs_ptrs: Option<CudaSlice<u64>>,
    d_embed_ds_ptrs: Option<CudaSlice<u64>>,
    decode_graph: Option<CudaGraph>,

    // Reusable decode buffers (T = 1)
    d_x: CudaSlice<f32>,
    d_q: CudaSlice<f32>,
    d_k: CudaSlice<f32>,
    d_v: CudaSlice<f32>,
    d_logits: CudaSlice<f32>,
}

impl TalkerModel {
    pub fn load(rt: &CudaRuntime, gf: &GgufFile, max_seq_len: usize) -> Result<Self> {
        let hidden_size = gf.get_u32("qwen3-tts.talker.embedding_length")? as usize;
        let intermediate_size = gf.get_u32("qwen3-tts.talker.feed_forward_length")? as usize;
        let num_layers = gf.get_u32("qwen3-tts.talker.block_count")? as usize;
        let n_head_q = gf.get_u32("qwen3-tts.talker.attention.head_count")? as usize;
        let n_head_kv = gf.get_u32("qwen3-tts.talker.attention.head_count_kv")? as usize;
        let head_dim = gf.get_u32("qwen3-tts.talker.attention.key_length")? as usize;
        let vocab_size = gf.get_u32("qwen3-tts.talker.vocab_size")? as usize;
        let text_hidden_size = gf.get_u32("qwen3-tts.talker.text_hidden_size")? as usize;
        let num_code_groups = gf.get_u32("qwen3-tts.num_code_groups")? as usize;
        let rope_theta = gf.get_f32("qwen3-tts.talker.rope.freq_base")?;
        let rms_eps = gf.get_f32("qwen3-tts.talker.attention.layer_norm_rms_epsilon")?;
        let model_type = gf.get_str("qwen3-tts.model_type")?.to_string();
        let model_size = gf.get_str("qwen3-tts.model_size")?.to_string();

        let codec_specials = CodecSpecials {
            pad_id: gf.get_u32("qwen3-tts.codec.pad_id")? as i32,
            bos_id: gf.get_u32("qwen3-tts.codec.bos_id")? as i32,
            eos_id: gf.get_u32("qwen3-tts.codec.eos_id")? as i32,
            think_id: gf.get_u32("qwen3-tts.codec.think_id")? as i32,
            nothink_id: gf.get_u32("qwen3-tts.codec.nothink_id")? as i32,
            think_bos_id: gf.get_u32("qwen3-tts.codec.think_bos_id")? as i32,
            think_eos_id: gf.get_u32("qwen3-tts.codec.think_eos_id")? as i32,
        };
        let text_specials = TextSpecials {
            im_start_id: gf.get_u32("qwen3-tts.text.im_start_id")? as i32,
            im_end_id: gf.get_u32("qwen3-tts.text.im_end_id")? as i32,
            tts_pad_id: gf.get_u32("qwen3-tts.text.tts_pad_id")? as i32,
            tts_bos_id: gf.get_u32("qwen3-tts.text.tts_bos_id")? as i32,
            tts_eos_id: gf.get_u32("qwen3-tts.text.tts_eos_id")? as i32,
        };

        let mut languages = Vec::new();
        if let (Ok(names), Ok(ids)) = (
            gf.get_str_array("qwen3-tts.codec.language_names"),
            gf.get_i32_array("qwen3-tts.codec.language_ids"),
        ) {
            for (n, id) in names.iter().zip(ids.iter()) {
                languages.push(LanguageEntry {
                    name: n.to_lowercase(),
                    id: *id,
                });
            }
        }

        let mut speakers = Vec::new();
        if let (Ok(names), Ok(ids), Ok(dialects)) = (
            gf.get_str_array("qwen3-tts.codec.speaker_names"),
            gf.get_i32_array("qwen3-tts.codec.speaker_ids"),
            gf.get_str_array("qwen3-tts.codec.speaker_dialects"),
        ) {
            for ((n, id), d) in names.iter().zip(ids.iter()).zip(dialects.iter()) {
                speakers.push(SpeakerEntry {
                    name: n.to_lowercase(),
                    id: *id,
                    dialect: d.to_lowercase(),
                });
            }
        }

        let gen_defaults = GenerationDefaults {
            do_sample: gf.get_bool("generation.do_sample").unwrap_or(true),
            top_k: gf.get_u32("generation.top_k").unwrap_or(50) as usize,
            top_p: gf.get_f32("generation.top_p").unwrap_or(1.0),
            temperature: gf.get_f32("generation.temperature").unwrap_or(0.9),
            repetition_penalty: gf.get_f32("generation.repetition_penalty").unwrap_or(1.05),
            subtalker_do_sample: gf.get_bool("generation.subtalker_do_sample").unwrap_or(true),
            subtalker_top_k: gf.get_u32("generation.subtalker_top_k").unwrap_or(50) as usize,
            subtalker_top_p: gf.get_f32("generation.subtalker_top_p").unwrap_or(1.0),
            subtalker_temperature: gf.get_f32("generation.subtalker_temperature").unwrap_or(0.9),
            max_new_tokens: gf.get_u32("generation.max_new_tokens").unwrap_or(2048) as usize,
        };

        let codec_embd = rt.load_linear_q8(gf, "talker.codec_embd.weight")?;
        let codec_head = rt.load_linear_q8(gf, "talker.codec_head.weight")?;
        let output_norm = rt.upload_gguf_f32(gf, "talker.output_norm.weight")?;
        let text_proj_fc1_w = rt.load_linear_q8(gf, "talker.text_proj.fc1.weight")?;
        let text_proj_fc1_b = rt.upload_gguf_f32(gf, "talker.text_proj.fc1.bias")?;
        let text_proj_fc2_w = rt.load_linear_q8(gf, "talker.text_proj.fc2.weight")?;
        let text_proj_fc2_b = rt.upload_gguf_f32(gf, "talker.text_proj.fc2.bias")?;

        let mut layers = Vec::with_capacity(num_layers);
        let mut k_cache = Vec::with_capacity(num_layers);
        let mut v_cache = Vec::with_capacity(num_layers);
        let kv_elems = n_head_kv * max_seq_len * head_dim;

        for l in 0..num_layers {
            let p = format!("talker.blk.{l}");
            layers.push(TalkerLayer {
                attn_norm: rt.upload_gguf_f32(gf, &format!("{p}.attn_norm.weight"))?,
                attn_q: rt.load_linear_q8(gf, &format!("{p}.attn_q.weight"))?,
                attn_k: rt.load_linear_q8(gf, &format!("{p}.attn_k.weight"))?,
                attn_v: rt.load_linear_q8(gf, &format!("{p}.attn_v.weight"))?,
                attn_output: rt.load_linear_q8(gf, &format!("{p}.attn_output.weight"))?,
                attn_q_norm: rt.upload_gguf_f32(gf, &format!("{p}.attn_q_norm.weight"))?,
                attn_k_norm: rt.upload_gguf_f32(gf, &format!("{p}.attn_k_norm.weight"))?,
                ffn_norm: rt.upload_gguf_f32(gf, &format!("{p}.ffn_norm.weight"))?,
                ffn_gate: rt.load_linear_q8(gf, &format!("{p}.ffn_gate.weight"))?,
                ffn_up: rt.load_linear_q8(gf, &format!("{p}.ffn_up.weight"))?,
                ffn_down: rt.load_linear_q8(gf, &format!("{p}.ffn_down.weight"))?,
            });
            k_cache.push(rt.stream.alloc_zeros::<f16>(kv_elems)?);
            v_cache.push(rt.stream.alloc_zeros::<f16>(kv_elems)?);
        }

        let q_dim = n_head_q * head_dim;
        let kv_dim = n_head_kv * head_dim;

        Ok(Self {
            hidden_size,
            intermediate_size,
            num_layers,
            n_head_q,
            n_head_kv,
            head_dim,
            vocab_size,
            text_hidden_size,
            num_code_groups,
            rope_theta,
            rms_eps,
            max_seq_len,
            model_type,
            model_size,
            codec_specials,
            text_specials,
            languages,
            speakers,
            gen_defaults,
            prompt_cache: None,
            codec_embd,
            codec_head,
            output_norm,
            text_proj_fc1_w,
            text_proj_fc1_b,
            text_proj_fc2_w,
            text_proj_fc2_b,
            layers,
            k_cache,
            v_cache,
            kv_len: 0,
            hidden_bridge: rt.stream.alloc_zeros::<f32>(hidden_size)?,
            d_pos: rt.stream.alloc_zeros::<i32>(1)?,
            d_prev_codes: rt.stream.alloc_zeros::<i32>(num_code_groups)?,
            d_overlay: rt.stream.alloc_zeros::<f32>(hidden_size)?,
            d_embed_qs_ptrs: None,
            d_embed_ds_ptrs: None,
            decode_graph: None,
            d_x: rt.stream.alloc_zeros::<f32>(hidden_size)?,
            d_q: rt.stream.alloc_zeros::<f32>(q_dim)?,
            d_k: rt.stream.alloc_zeros::<f32>(kv_dim)?,
            d_v: rt.stream.alloc_zeros::<f32>(kv_dim)?,
            d_logits: rt.stream.alloc_zeros::<f32>(vocab_size)?,
        })
    }

    pub fn register_cp_embeddings(
        &mut self,
        rt: &CudaRuntime,
        cp_codec_embds: &[Q8SoaMatrix],
    ) -> Result<()> {
        let mut qs_host = Vec::with_capacity(self.num_code_groups);
        let mut ds_host = Vec::with_capacity(self.num_code_groups);
        {
            let (qp, _gq) = self.codec_embd.qs.device_ptr(&rt.stream);
            let (dp, _gd) = self.codec_embd.ds.device_ptr(&rt.stream);
            qs_host.push(qp);
            ds_host.push(dp);
        }
        for table in cp_codec_embds {
            let (qp, _gq) = table.qs.device_ptr(&rt.stream);
            let (dp, _gd) = table.ds.device_ptr(&rt.stream);
            qs_host.push(qp);
            ds_host.push(dp);
        }
        self.d_embed_qs_ptrs = Some(rt.stream.clone_htod(&qs_host)?);
        self.d_embed_ds_ptrs = Some(rt.stream.clone_htod(&ds_host)?);
        self.decode_graph = None;
        Ok(())
    }

    /// Run text projection on GPU: text_embd rows [T, text_hidden] -> [T, hidden].
    pub fn project_text_rows(
        &self,
        rt: &mut CudaRuntime,
        text_rows_f32: &[f32],
        count: usize,
    ) -> Result<Vec<f32>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let x = rt.upload_f32(text_rows_f32)?;
        let mut h = unsafe { rt.stream.alloc::<f32>(count * self.text_hidden_size)? };
        ops::linear_q8_soa(
            rt,
            &self.text_proj_fc1_w,
            &x,
            Some(&self.text_proj_fc1_b),
            &mut h,
            count,
        )?;
        ops::silu_inplace_f32(rt, &mut h, count * self.text_hidden_size)?;
        let mut out = unsafe { rt.stream.alloc::<f32>(count * self.hidden_size)? };
        ops::linear_q8_soa(
            rt,
            &self.text_proj_fc2_w,
            &h,
            Some(&self.text_proj_fc2_b),
            &mut out,
            count,
        )?;
        let host = rt.stream.clone_dtoh(&out)?;
        Ok(host)
    }

    pub fn warm_prompt_cache(&mut self, rt: &mut CudaRuntime, gf: &GgufFile) -> Result<()> {
        let hidden = self.hidden_size;
        let th = self.text_hidden_size;
        let ids = [
            self.text_specials.tts_bos_id,
            self.text_specials.tts_eos_id,
            self.text_specials.tts_pad_id,
        ];
        let mut rows = vec![0.0f32; 3 * th];
        for (i, &id) in ids.iter().enumerate() {
            gf.dequant_row_f32("talker.text_embd.weight", id as usize, &mut rows[i * th..(i + 1) * th])?;
        }
        let proj = self.project_text_rows(rt, &rows, 3)?;
        let mut codec_pad_emb = vec![0.0f32; hidden];
        let mut codec_bos_emb = vec![0.0f32; hidden];
        gf.dequant_row_f32("talker.codec_embd.weight", self.codec_specials.pad_id as usize, &mut codec_pad_emb)?;
        gf.dequant_row_f32("talker.codec_embd.weight", self.codec_specials.bos_id as usize, &mut codec_bos_emb)?;
        self.prompt_cache = Some(PromptCache {
            tts_bos_emb: proj[0..hidden].to_vec(),
            tts_eos_emb: proj[hidden..2 * hidden].to_vec(),
            tts_pad_emb: proj[2 * hidden..3 * hidden].to_vec(),
            codec_pad_emb,
            codec_bos_emb,
        });
        Ok(())
    }

    pub fn prefill(
        &mut self,
        rt: &mut CudaRuntime,
        input_embed: &[f32],
        t_ctx: usize,
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(
            t_ctx <= self.max_seq_len,
            "prefill T_ctx={t_ctx} exceeds max_seq_len={}",
            self.max_seq_len
        );
        self.kv_len = 0;

        let hidden = self.hidden_size;
        let q_dim = self.n_head_q * self.head_dim;
        let kv_dim = self.n_head_kv * self.head_dim;
        let inter = self.intermediate_size;
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();

        let mut x = rt.upload_f32(input_embed)?;
        let mut norm = unsafe { rt.stream.alloc::<f32>(t_ctx * hidden)? };
        let mut q = unsafe { rt.stream.alloc::<f32>(t_ctx * q_dim)? };
        let mut k = unsafe { rt.stream.alloc::<f32>(t_ctx * kv_dim)? };
        let mut v = unsafe { rt.stream.alloc::<f32>(t_ctx * kv_dim)? };
        let mut attn = unsafe { rt.stream.alloc::<f32>(t_ctx * q_dim)? };
        let mut proj = unsafe { rt.stream.alloc::<f32>(t_ctx * hidden)? };
        let mut res = unsafe { rt.stream.alloc::<f32>(t_ctx * hidden)? };
        let mut gate = unsafe { rt.stream.alloc::<f32>(t_ctx * inter)? };
        let mut up = unsafe { rt.stream.alloc::<f32>(t_ctx * inter)? };
        let mut mid = unsafe { rt.stream.alloc::<f32>(t_ctx * inter)? };

        let use_f16_share = t_ctx > 2;
        let use_cublas_attn =
            t_ctx > 16 && t_ctx <= 1024 && self.n_head_q == 2 * self.n_head_kv;
        let mut attn_bufs = if use_cublas_attn {
            let group = self.n_head_q / self.n_head_kv;
            let qg = unsafe { rt.stream.alloc::<f16>(self.n_head_kv * group * t_ctx * self.head_dim)? };
            let sc = unsafe { rt.stream.alloc::<f32>(self.n_head_kv * group * t_ctx * t_ctx)? };
            let pr = unsafe { rt.stream.alloc::<f16>(self.n_head_kv * group * t_ctx * t_ctx)? };
            let og = unsafe { rt.stream.alloc::<f32>(self.n_head_kv * group * t_ctx * self.head_dim)? };
            Some((qg, sc, pr, og))
        } else {
            None
        };

        for l in 0..self.num_layers {
            let layer = &self.layers[l];
            ops::rms_norm_f32(rt, &x, &layer.attn_norm, &mut norm, t_ctx, hidden, self.rms_eps)?;
            if use_f16_share {
                ops::cast_x_to_f16_scratch(rt, &norm, t_ctx * hidden)?;
                ops::linear_q8_soa_from_f16_x(rt, &layer.attn_q, None, &mut q, t_ctx)?;
                ops::linear_q8_soa_from_f16_x(rt, &layer.attn_k, None, &mut k, t_ctx)?;
                ops::linear_q8_soa_from_f16_x(rt, &layer.attn_v, None, &mut v, t_ctx)?;
            } else {
                ops::linear_q8_soa(rt, &layer.attn_q, &norm, None, &mut q, t_ctx)?;
                ops::linear_q8_soa(rt, &layer.attn_k, &norm, None, &mut k, t_ctx)?;
                ops::linear_q8_soa(rt, &layer.attn_v, &norm, None, &mut v, t_ctx)?;
            }
            ops::qk_norm_rope_neox_f32(
                rt,
                &mut q,
                &mut k,
                Some(&layer.attn_q_norm),
                Some(&layer.attn_k_norm),
                t_ctx,
                self.n_head_q,
                self.n_head_kv,
                self.head_dim,
                0,
                self.rope_theta,
                self.rms_eps,
            )?;
            ops::kv_cache_write_f16(
                rt,
                &k,
                &v,
                &mut self.k_cache[l],
                &mut self.v_cache[l],
                t_ctx,
                self.n_head_kv,
                self.head_dim,
                0,
                self.max_seq_len,
            )?;
            if let Some((ref mut qg, ref mut sc, ref mut pr, ref mut og)) = attn_bufs {
                ops::gqa_attention_prefill_cublas(
                    rt,
                    &q,
                    &self.k_cache[l],
                    &self.v_cache[l],
                    &mut attn,
                    qg,
                    sc,
                    pr,
                    og,
                    t_ctx,
                    self.n_head_q,
                    self.n_head_kv,
                    self.head_dim,
                    self.max_seq_len,
                    scale,
                )?;
            } else {
                ops::gqa_attention_prefill_f16kv(
                    rt,
                    &q,
                    &self.k_cache[l],
                    &self.v_cache[l],
                    &mut attn,
                    t_ctx,
                    self.n_head_q,
                    self.n_head_kv,
                    0,
                    self.max_seq_len,
                    scale,
                )?;
            }
            ops::linear_q8_soa(rt, &layer.attn_output, &attn, None, &mut proj, t_ctx)?;
            ops::add_f32(rt, &x, &proj, &mut res, t_ctx * hidden)?;
            std::mem::swap(&mut x, &mut res);

            ops::rms_norm_f32(rt, &x, &layer.ffn_norm, &mut norm, t_ctx, hidden, self.rms_eps)?;
            if use_f16_share {
                ops::cast_x_to_f16_scratch(rt, &norm, t_ctx * hidden)?;
                ops::linear_q8_soa_from_f16_x(rt, &layer.ffn_gate, None, &mut gate, t_ctx)?;
                ops::linear_q8_soa_from_f16_x(rt, &layer.ffn_up, None, &mut up, t_ctx)?;
            } else {
                ops::linear_q8_soa(rt, &layer.ffn_gate, &norm, None, &mut gate, t_ctx)?;
                ops::linear_q8_soa(rt, &layer.ffn_up, &norm, None, &mut up, t_ctx)?;
            }
            ops::swiglu_f32(rt, &gate, &up, &mut mid, t_ctx * inter)?;
            ops::linear_q8_soa(rt, &layer.ffn_down, &mid, None, &mut proj, t_ctx)?;
            ops::add_f32(rt, &x, &proj, &mut res, t_ctx * hidden)?;
            std::mem::swap(&mut x, &mut res);
        }

        // Final norm on last token only -> hidden_bridge -> codec_head
        let last_off = (t_ctx - 1) * hidden;
        let last_in = x.slice(last_off..last_off + hidden);
        rt.stream.memcpy_dtod(&last_in, &mut self.d_x)?;
        ops::rms_norm_f32(
            rt,
            &self.d_x,
            &self.output_norm,
            &mut self.hidden_bridge,
            1,
            hidden,
            self.rms_eps,
        )?;
        ops::linear_q8_soa(
            rt,
            &self.codec_head,
            &self.hidden_bridge,
            None,
            &mut self.d_logits,
            1,
        )?;

        self.kv_len = t_ctx;
        Ok(rt.stream.clone_dtoh(&self.d_logits)?)
    }

    fn record_decode_step(&mut self, rt: &mut CudaRuntime) -> Result<()> {
        let hidden = self.hidden_size;
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();

        let qs_ptrs = self.d_embed_qs_ptrs.as_ref().expect("register_cp_embeddings not called");
        let ds_ptrs = self.d_embed_ds_ptrs.as_ref().expect("register_cp_embeddings not called");

        ops::compose_talker_embed_16(
            rt,
            qs_ptrs,
            ds_ptrs,
            &self.d_prev_codes,
            &self.d_overlay,
            &mut self.d_x,
            hidden,
        )?;

        for l in 0..self.num_layers {
            let layer = &self.layers[l];
            ops::rms_norm_quantize_q8_1_into_scratch(rt, &self.d_x, &layer.attn_norm, 1, hidden, self.rms_eps)?;
            ops::gemv_q8_soa_qkv_n1_from_q8_1(
                rt,
                &layer.attn_q,
                &layer.attn_k,
                &layer.attn_v,
                &mut self.d_q,
                &mut self.d_k,
                &mut self.d_v,
            )?;
            ops::qk_norm_rope_kv_write_decode_f16(
                rt,
                &mut self.d_q,
                &self.d_k,
                &self.d_v,
                &layer.attn_q_norm,
                &layer.attn_k_norm,
                &mut self.k_cache[l],
                &mut self.v_cache[l],
                self.n_head_q,
                self.n_head_kv,
                self.head_dim,
                Some(&self.d_pos),
                0,
                self.max_seq_len,
                self.rope_theta,
                self.rms_eps,
            )?;
            ops::gqa_attention_decode_splitk_f16kv_to_q8_soa(
                rt,
                &self.d_q,
                &self.k_cache[l],
                &self.v_cache[l],
                self.n_head_q,
                self.n_head_kv,
                8,
                Some(&self.d_pos),
                0,
                self.max_seq_len,
                scale,
            )?;
            ops::gemv_q8_soa_n1_add_from_q8_1(rt, &layer.attn_output, &mut self.d_x)?;

            ops::rms_norm_quantize_q8_1_into_scratch(rt, &self.d_x, &layer.ffn_norm, 1, hidden, self.rms_eps)?;
            ops::gemv_q8_soa_glu_q8_soa_n1_to_b(rt, &layer.ffn_gate, &layer.ffn_up)?;
            ops::gemv_q8_soa_n1_add_from_q8_1_b(rt, &layer.ffn_down, &mut self.d_x)?;
        }

        ops::rms_norm_f32(
            rt,
            &self.d_x,
            &self.output_norm,
            &mut self.hidden_bridge,
            1,
            hidden,
            self.rms_eps,
        )?;
        ops::quantize_into_scratch(rt, &self.hidden_bridge, hidden, 1)?;
        ops::gemv_q8_soa_from_q8_1(rt, &self.codec_head, None, &mut self.d_logits, 1)?;
        Ok(())
    }

    pub fn decode_step(
        &mut self,
        rt: &mut CudaRuntime,
        prev_codes: &[i32],
        cp_codec_embds: &[Q8SoaMatrix],
        overlay_f32: &[f32],
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(
            self.kv_len < self.max_seq_len,
            "KV cache full (kv_len={}, max_seq_len={})",
            self.kv_len,
            self.max_seq_len
        );
        if self.d_embed_qs_ptrs.is_none() {
            self.register_cp_embeddings(rt, cp_codec_embds)?;
        }

        let pos = self.kv_len;
        let seq_len = pos + 1;

        rt.stream.memcpy_htod(&[pos as i32], &mut self.d_pos)?;
        rt.stream.memcpy_htod(prev_codes, &mut self.d_prev_codes)?;
        rt.stream.memcpy_htod(overlay_f32, &mut self.d_overlay)?;

        if self.decode_graph.is_none() {
            let max_dim = self.intermediate_size.max(self.n_head_q * self.head_dim).max(self.hidden_size);
            rt.ensure_q8_1_scratch(1, max_dim)?;
            rt.stream.begin_capture(cuda_sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let res = self.record_decode_step(rt);
            let graph = rt
                .stream
                .end_capture(cuda_sys::CUgraphInstantiate_flags(0))?;
            res?;
            if let Some(ref g) = graph {
                g.upload()?;
            }
            self.decode_graph = graph;
        }

        self.decode_graph
            .as_ref()
            .expect("decode_graph captured")
            .launch()?;

        self.kv_len = seq_len;
        Ok(rt.stream.clone_dtoh(&self.d_logits)?)
    }

    pub fn read_hidden_bridge(&self, rt: &CudaRuntime) -> Result<Vec<f32>> {
        Ok(rt.stream.clone_dtoh(&self.hidden_bridge)?)
    }
}
