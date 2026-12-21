use crate::cuda::ops;
use crate::cuda::{CudaRuntime, LinearWeight};
use crate::gguf::GgufFile;
use crate::ref_store::RVQ_NUM_CODEBOOKS;
use anyhow::{bail, Result};
use cudarc::driver::CudaSlice;
use half::f16;

const SEANET_NUM_STAGES: usize = 4;
const NUM_SEMANTIC: usize = 1;
const NUM_ACOUSTIC: usize = 15;
const RES_PY_IDX: [usize; SEANET_NUM_STAGES] = [1, 4, 7, 10];
const DOWN_PY_IDX: [usize; SEANET_NUM_STAGES] = [3, 6, 9, 12];

struct Conv1dGpu {
    w_f16: CudaSlice<f16>,
    b: Option<CudaSlice<f32>>,
    ic: usize,
    oc: usize,
    k: usize,
}

struct SeanetStage {
    res_c0: Conv1dGpu,
    res_c1: Conv1dGpu,
    down: Conv1dGpu,
    ratio: usize,
}

struct EncTransformerLayer {
    attn_norm_w: CudaSlice<f32>,
    attn_norm_b: CudaSlice<f32>,
    q_proj: LinearWeight,
    k_proj: LinearWeight,
    v_proj: LinearWeight,
    o_proj: LinearWeight,
    attn_scale: CudaSlice<f32>,
    ffn_norm_w: CudaSlice<f32>,
    ffn_norm_b: CudaSlice<f32>,
    fc1: LinearWeight,
    fc2: LinearWeight,
    ffn_scale: CudaSlice<f32>,
}

struct RvqEncodeSideCpu {
    num_layers: usize,
    codebook_size: usize,
    codebook_dim: usize,
    hidden_size: usize,
    input_proj: Vec<f32>,     // [codebook_dim, hidden_size]
    codebooks: Vec<Vec<f32>>, // num_layers x [codebook_size * codebook_dim]
    sqsum: Vec<Vec<f32>>,     // num_layers x [codebook_size]
}

pub struct CodecEncoder {
    init_conv: Conv1dGpu,
    stages: Vec<SeanetStage>,
    last_conv: Conv1dGpu,

    hidden_size: usize,
    n_head_q: usize,
    n_head_kv: usize,
    head_dim: usize,
    intermediate_size: usize,
    rope_theta: f32,
    norm_eps: f32,
    layers: Vec<EncTransformerLayer>,

    downsample: Conv1dGpu,

    semantic: RvqEncodeSideCpu,
    acoustic: RvqEncodeSideCpu,
}

fn load_conv1d_gpu(rt: &CudaRuntime, gf: &GgufFile, w_name: &str, b_name: Option<&str>) -> Result<Conv1dGpu> {
    let info = gf.tensor_info(w_name)?;
    if info.dims.len() != 3 {
        bail!("expected 3D conv weight for '{w_name}', got {:?}", info.dims);
    }
    let k = info.dims[0];
    let ic = info.dims[1];
    let oc = info.dims[2];
    let w_f16 = rt.upload_gguf_f16(gf, w_name)?;
    let b = match b_name {
        Some(bn) => Some(rt.upload_gguf_f32(gf, bn)?),
        None => None,
    };
    Ok(Conv1dGpu { w_f16, b, ic, oc, k })
}

fn load_rvq_side_cpu(
    gf: &GgufFile,
    prefix: &str,
    num_layers: usize,
    codebook_size: usize,
    codebook_dim: usize,
    hidden_size: usize,
) -> Result<RvqEncodeSideCpu> {
    let input_proj = gf.tensor_to_f32_vec(&format!("{prefix}.input_proj.weight"))?;
    let mut codebooks = Vec::with_capacity(num_layers);
    let mut sqsum = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        let cb = gf.tensor_to_f32_vec(&format!("{prefix}.{l}.codebook"))?;
        if cb.len() != codebook_size * codebook_dim {
            bail!(
                "codebook {prefix}.{l}.codebook has {} elems, expected {}",
                cb.len(),
                codebook_size * codebook_dim
            );
        }
        let mut sq = vec![0.0f32; codebook_size];
        for e in 0..codebook_size {
            let row = &cb[e * codebook_dim..(e + 1) * codebook_dim];
            sq[e] = row.iter().map(|&v| v * v).sum();
        }
        codebooks.push(cb);
        sqsum.push(sq);
    }
    Ok(RvqEncodeSideCpu {
        num_layers,
        codebook_size,
        codebook_dim,
        hidden_size,
        input_proj,
        codebooks,
        sqsum,
    })
}

fn rvq_encode_side(side: &RvqEncodeSideCpu, hidden_tc: &[f32], t_frames: usize, out_codes: &mut Vec<i32>) {
    let h = side.hidden_size;
    let d = side.codebook_dim;
    let e_cnt = side.codebook_size;

    // Project [T, hidden] -> [T, codebook_dim]
    let mut res = vec![0.0f32; t_frames * d];
    for t in 0..t_frames {
        let x = &hidden_tc[t * h..(t + 1) * h];
        let y = &mut res[t * d..(t + 1) * d];
        for o in 0..d {
            let w_row = &side.input_proj[o * h..(o + 1) * h];
            let mut acc = 0.0f32;
            for i in 0..h {
                acc += x[i] * w_row[i];
            }
            y[o] = acc;
        }
    }

    // Residual VQ argmin loop; outputs [num_layers, T] row-major.
    for l in 0..side.num_layers {
        let cb = &side.codebooks[l];
        let sq = &side.sqsum[l];
        for t in 0..t_frames {
            let r = &mut res[t * d..(t + 1) * d];
            let mut best_e = 0usize;
            let mut best_sc = f32::INFINITY;
            for e in 0..e_cnt {
                let c = &cb[e * d..(e + 1) * d];
                let mut dot = 0.0f32;
                for i in 0..d {
                    dot += r[i] * c[i];
                }
                let sc = sq[e] - 2.0 * dot;
                if sc < best_sc {
                    best_sc = sc;
                    best_e = e;
                }
            }
            out_codes.push(best_e as i32);
            let c = &cb[best_e * d..(best_e + 1) * d];
            for i in 0..d {
                r[i] -= c[i];
            }
        }
    }
}

impl CodecEncoder {
    pub fn load(rt: &CudaRuntime, gf: &GgufFile) -> Result<Self> {
        let up_ratios = gf.get_i32_array("qwen3-tts-tokenizer.encoder.upsampling_ratios")?;
        if up_ratios.len() != SEANET_NUM_STAGES {
            bail!(
                "expected {SEANET_NUM_STAGES} upsampling_ratios, got {:?}",
                up_ratios
            );
        }
        let ratios: Vec<usize> = up_ratios.iter().rev().map(|&r| r as usize).collect();

        let init_conv = load_conv1d_gpu(
            rt,
            gf,
            "tok_enc.conv.0.weight",
            Some("tok_enc.conv.0.bias"),
        )?;
        let mut stages = Vec::with_capacity(SEANET_NUM_STAGES);
        for i in 0..SEANET_NUM_STAGES {
            let rp = RES_PY_IDX[i];
            let dp = DOWN_PY_IDX[i];
            let res_c0 = load_conv1d_gpu(
                rt,
                gf,
                &format!("tok_enc.res.{rp}.blk.1.weight"),
                Some(&format!("tok_enc.res.{rp}.blk.1.bias")),
            )?;
            let res_c1 = load_conv1d_gpu(
                rt,
                gf,
                &format!("tok_enc.res.{rp}.blk.3.weight"),
                Some(&format!("tok_enc.res.{rp}.blk.3.bias")),
            )?;
            let down = load_conv1d_gpu(
                rt,
                gf,
                &format!("tok_enc.conv.{dp}.weight"),
                Some(&format!("tok_enc.conv.{dp}.bias")),
            )?;
            stages.push(SeanetStage {
                res_c0,
                res_c1,
                down,
                ratio: ratios[i],
            });
        }
        let last_conv = load_conv1d_gpu(
            rt,
            gf,
            "tok_enc.conv.14.weight",
            Some("tok_enc.conv.14.bias"),
        )?;

        let hidden_size = gf.get_u32("qwen3-tts-tokenizer.encoder.hidden_size")? as usize;
        let num_layers = gf.get_u32("qwen3-tts-tokenizer.encoder.num_hidden_layers")? as usize;
        let n_head_q = gf.get_u32("qwen3-tts-tokenizer.encoder.num_attention_heads")? as usize;
        let n_head_kv = gf.get_u32("qwen3-tts-tokenizer.encoder.num_key_value_heads")? as usize;
        let head_dim = gf.get_u32("qwen3-tts-tokenizer.encoder.head_dim")? as usize;
        let intermediate_size = gf.get_u32("qwen3-tts-tokenizer.encoder.intermediate_size")? as usize;
        let rope_theta = gf.get_f32("qwen3-tts-tokenizer.encoder.rope_theta")?;
        let norm_eps = gf.get_f32("qwen3-tts-tokenizer.encoder.norm_eps")?;
        if n_head_q != n_head_kv || head_dim != 64 {
            bail!(
                "codec encoder expects MHA head_dim=64, got n_head_q={n_head_q}, n_head_kv={n_head_kv}, head_dim={head_dim}"
            );
        }

        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let p = format!("tok_enc.blk.{l}");
            layers.push(EncTransformerLayer {
                attn_norm_w: rt.upload_gguf_f32(gf, &format!("{p}.attn_norm.weight"))?,
                attn_norm_b: rt.upload_gguf_f32(gf, &format!("{p}.attn_norm.bias"))?,
                q_proj: rt.load_linear_any(gf, &format!("{p}.attn_q.weight"))?,
                k_proj: rt.load_linear_any(gf, &format!("{p}.attn_k.weight"))?,
                v_proj: rt.load_linear_any(gf, &format!("{p}.attn_v.weight"))?,
                o_proj: rt.load_linear_any(gf, &format!("{p}.attn_output.weight"))?,
                attn_scale: rt.upload_gguf_f32(gf, &format!("{p}.attn_scale"))?,
                ffn_norm_w: rt.upload_gguf_f32(gf, &format!("{p}.ffn_norm.weight"))?,
                ffn_norm_b: rt.upload_gguf_f32(gf, &format!("{p}.ffn_norm.bias"))?,
                fc1: rt.load_linear_any(gf, &format!("{p}.ffn_up.weight"))?,
                fc2: rt.load_linear_any(gf, &format!("{p}.ffn_down.weight"))?,
                ffn_scale: rt.upload_gguf_f32(gf, &format!("{p}.ffn_scale"))?,
            });
        }

        let downsample = load_conv1d_gpu(rt, gf, "tok_enc.downsample.weight", None)?;

        let codebook_size = gf.get_u32("qwen3-tts-tokenizer.encoder.codebook_size")? as usize;
        let codebook_dim =
            gf.get_u32("qwen3-tts-tokenizer.encoder.vector_quantization_hidden_dim")? as usize;

        let semantic = load_rvq_side_cpu(
            gf,
            "tok_enc.vq_semantic",
            NUM_SEMANTIC,
            codebook_size,
            codebook_dim,
            hidden_size,
        )?;
        let acoustic = load_rvq_side_cpu(
            gf,
            "tok_enc.vq_acoustic",
            NUM_ACOUSTIC,
            codebook_size,
            codebook_dim,
            hidden_size,
        )?;

        Ok(Self {
            init_conv,
            stages,
            last_conv,
            hidden_size,
            n_head_q,
            n_head_kv,
            head_dim,
            intermediate_size,
            rope_theta,
            norm_eps,
            layers,
            downsample,
            semantic,
            acoustic,
        })
    }

    /// Encode 24 kHz mono f32 audio into packed `[16, T]` row-major RVQ codes.
    /// Truncates input to a multiple of 1920 samples (12.5 Hz frame hop).
    pub fn encode_audio_24k(
        &self,
        rt: &mut CudaRuntime,
        audio_24k: &[f32],
    ) -> Result<(Vec<i32>, usize)> {
        let aligned_n = (audio_24k.len() / 1920) * 1920;
        if aligned_n < 1920 {
            bail!(
                "audio too short for codec encoder ({} samples, need >= 1920)",
                audio_24k.len()
            );
        }

        // Stage 1: SEANet (pad_mode = 0 constant zero).
        let mut t = aligned_n;
        let d_audio = rt.upload_f32(&audio_24k[..aligned_n])?;
        let mut x = unsafe { rt.stream.alloc::<f32>(self.init_conv.oc * t)? };
        ops::conv1d_causal_stride_f16(
            rt,
            &d_audio,
            &self.init_conv.w_f16,
            self.init_conv.b.as_ref(),
            &mut x,
            self.init_conv.ic,
            self.init_conv.oc,
            self.init_conv.k,
            1,
            1,
            0,
            t,
        )?;
        drop(d_audio);

        for st in &self.stages {
            // ResNet block: ELU -> c0 -> ELU -> c1 -> + skip
            let mut h = unsafe { rt.stream.alloc::<f32>(st.res_c0.ic * t)? };
            rt.stream.memcpy_dtod(&x, &mut h)?;
            ops::elu_inplace_f32(rt, &mut h, st.res_c0.ic * t)?;

            let mut mid = unsafe { rt.stream.alloc::<f32>(st.res_c0.oc * t)? };
            ops::conv1d_causal_stride_f16(
                rt,
                &h,
                &st.res_c0.w_f16,
                st.res_c0.b.as_ref(),
                &mut mid,
                st.res_c0.ic,
                st.res_c0.oc,
                st.res_c0.k,
                1,
                1,
                0,
                t,
            )?;
            ops::elu_inplace_f32(rt, &mut mid, st.res_c0.oc * t)?;

            let mut res_out = unsafe { rt.stream.alloc::<f32>(st.res_c1.oc * t)? };
            ops::conv1d_causal_stride_f16(
                rt,
                &mid,
                &st.res_c1.w_f16,
                st.res_c1.b.as_ref(),
                &mut res_out,
                st.res_c1.ic,
                st.res_c1.oc,
                st.res_c1.k,
                1,
                1,
                0,
                t,
            )?;
            ops::add_f32(rt, &x, &res_out, &mut h, st.res_c1.oc * t)?;

            // Downsample: ELU -> conv(k=2*r, stride=r)
            ops::elu_inplace_f32(rt, &mut h, st.down.ic * t)?;
            let t_next = t.div_ceil(st.ratio);
            let mut y = unsafe { rt.stream.alloc::<f32>(st.down.oc * t_next)? };
            ops::conv1d_causal_stride_f16(
                rt,
                &h,
                &st.down.w_f16,
                st.down.b.as_ref(),
                &mut y,
                st.down.ic,
                st.down.oc,
                st.down.k,
                1,
                st.ratio,
                0,
                t,
            )?;
            x = y;
            t = t_next;
        }

        ops::elu_inplace_f32(rt, &mut x, self.last_conv.ic * t)?;
        let mut sea_out = unsafe { rt.stream.alloc::<f32>(self.last_conv.oc * t)? };
        ops::conv1d_causal_stride_f16(
            rt,
            &x,
            &self.last_conv.w_f16,
            self.last_conv.b.as_ref(),
            &mut sea_out,
            self.last_conv.ic,
            self.last_conv.oc,
            self.last_conv.k,
            1,
            1,
            0,
            t,
        )?;
        drop(x);

        // Transpose [hidden, T_25] -> [T_25, hidden] for transformer.
        let h_dim = self.hidden_size;
        let inter = self.intermediate_size;
        let qk_dim = self.n_head_q * self.head_dim;
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();

        let mut h_tc = unsafe { rt.stream.alloc::<f32>(t * h_dim)? };
        ops::transpose_2d_f32(rt, &sea_out, &mut h_tc, h_dim, t)?;
        drop(sea_out);

        // Stage 2: 8L Mimi Encoder Transformer (LayerNorm+bias, full causal, GELU erf, LayerScale).
        let mut norm = unsafe { rt.stream.alloc::<f32>(t * h_dim)? };
        let mut q = unsafe { rt.stream.alloc::<f32>(t * qk_dim)? };
        let mut k = unsafe { rt.stream.alloc::<f32>(t * qk_dim)? };
        let mut v = unsafe { rt.stream.alloc::<f32>(t * qk_dim)? };
        let mut attn = unsafe { rt.stream.alloc::<f32>(t * qk_dim)? };
        let mut o = unsafe { rt.stream.alloc::<f32>(t * h_dim)? };
        let mut mlp1 = unsafe { rt.stream.alloc::<f32>(t * inter)? };
        let mut mlp2 = unsafe { rt.stream.alloc::<f32>(t * h_dim)? };
        let mut next_h = unsafe { rt.stream.alloc::<f32>(t * h_dim)? };

        for layer in &self.layers {
            ops::layer_norm_f32(
                rt,
                &h_tc,
                &layer.attn_norm_w,
                &layer.attn_norm_b,
                &mut norm,
                t,
                h_dim,
                self.norm_eps,
            )?;
            ops::linear_any(rt, &layer.q_proj, &norm, None, &mut q, t)?;
            ops::linear_any(rt, &layer.k_proj, &norm, None, &mut k, t)?;
            ops::linear_any(rt, &layer.v_proj, &norm, None, &mut v, t)?;
            ops::qk_norm_rope_neox_f32(
                rt,
                &mut q,
                &mut k,
                None,
                None,
                t,
                self.n_head_q,
                self.n_head_kv,
                self.head_dim,
                0,
                self.rope_theta,
                self.norm_eps,
            )?;
            ops::causal_sliding_attention_f32(
                rt,
                &q,
                &k,
                &v,
                &mut attn,
                t,
                self.n_head_q,
                t, // full causal attention (NO sliding window)
                scale,
            )?;
            ops::linear_any(rt, &layer.o_proj, &attn, None, &mut o, t)?;
            ops::add_scaled_residual_f32(rt, &h_tc, &o, &layer.attn_scale, &mut next_h, t, h_dim)?;
            std::mem::swap(&mut h_tc, &mut next_h);

            ops::layer_norm_f32(
                rt,
                &h_tc,
                &layer.ffn_norm_w,
                &layer.ffn_norm_b,
                &mut norm,
                t,
                h_dim,
                self.norm_eps,
            )?;
            ops::linear_any(rt, &layer.fc1, &norm, None, &mut mlp1, t)?;
            ops::gelu_erf_f32(rt, &mut mlp1, t * inter)?;
            ops::linear_any(rt, &layer.fc2, &mlp1, None, &mut mlp2, t)?;
            ops::add_scaled_residual_f32(rt, &h_tc, &mlp2, &layer.ffn_scale, &mut next_h, t, h_dim)?;
            std::mem::swap(&mut h_tc, &mut next_h);
        }

        // Transpose [T_25, hidden] -> [hidden, T_25] for downsample conv.
        let mut d_in_ct = unsafe { rt.stream.alloc::<f32>(h_dim * t)? };
        ops::transpose_2d_f32(rt, &h_tc, &mut d_in_ct, t, h_dim)?;

        // Stage 3: Downsample k=4, s=2, pad_mode=1 (replicate), NO bias.
        let t_12 = t.div_ceil(2);
        let mut d_out_ct = unsafe { rt.stream.alloc::<f32>(self.downsample.oc * t_12)? };
        ops::conv1d_causal_stride_f16(
            rt,
            &d_in_ct,
            &self.downsample.w_f16,
            None,
            &mut d_out_ct,
            self.downsample.ic,
            self.downsample.oc,
            self.downsample.k,
            1,
            2,
            1, // pad_mode = replicate
            t,
        )?;

        // Transpose [512, T_12] -> [T_12, 512] and download for CPU RVQ encode.
        let mut d_out_tc = unsafe { rt.stream.alloc::<f32>(t_12 * self.downsample.oc)? };
        ops::transpose_2d_f32(rt, &d_out_ct, &mut d_out_tc, self.downsample.oc, t_12)?;
        let hidden_host = rt.stream.clone_dtoh(&d_out_tc)?;

        // Stage 4: CPU F32 16-codebook RVQ encode -> [16, T_12] row-major.
        let mut codes = Vec::with_capacity(RVQ_NUM_CODEBOOKS * t_12);
        rvq_encode_side(&self.semantic, &hidden_host, t_12, &mut codes);
        rvq_encode_side(&self.acoustic, &hidden_host, t_12, &mut codes);
        Ok((codes, t_12))
    }
}
