use crate::cuda::ops;
use crate::cuda::{CudaRuntime, Q8SoaMatrix};
use crate::gguf::GgufFile;
use anyhow::Result;
use cudarc::driver::CudaSlice;
use half::f16;

pub const TOKENIZER_SAMPLE_RATE: u32 = 24_000;
pub const TOKENIZER_HOP_LENGTH: usize = 1920;
const STREAM_CHUNK_FRAMES: usize = 32;

struct SnakeBetaParams {
    a: CudaSlice<f32>,
    inv_b: CudaSlice<f32>,
}

struct PreTfmLayer {
    attn_norm: CudaSlice<f32>,
    attn_q: Q8SoaMatrix,
    attn_k: Q8SoaMatrix,
    attn_v: Q8SoaMatrix,
    attn_output: Q8SoaMatrix,
    attn_scale: CudaSlice<f32>,
    ffn_norm: CudaSlice<f32>,
    ffn_gate: Q8SoaMatrix,
    ffn_up: Q8SoaMatrix,
    ffn_down: Q8SoaMatrix,
    ffn_scale: CudaSlice<f32>,
}

struct UpsampleBlock {
    conv_w: CudaSlice<f16>,
    conv_b: CudaSlice<f32>,
    dwconv_w: CudaSlice<f16>,
    dwconv_b: CudaSlice<f32>,
    norm_w: CudaSlice<f32>,
    norm_b: CudaSlice<f32>,
    pwconv1_w: Q8SoaMatrix,
    pwconv1_b: CudaSlice<f32>,
    pwconv2_w: Q8SoaMatrix,
    pwconv2_b: CudaSlice<f32>,
    gamma: CudaSlice<f32>,
}

struct DacResUnit {
    act1: SnakeBetaParams,
    c1w: CudaSlice<f16>,
    c1b: CudaSlice<f32>,
    act2: SnakeBetaParams,
    c2w: CudaSlice<f16>,
    c2b: CudaSlice<f32>,
    dilation: usize,
}

struct DacBlock {
    snake1: SnakeBetaParams,
    tcw: CudaSlice<f16>,
    tcb: CudaSlice<f32>,
    res: [DacResUnit; 3],
    in_ch: usize,
    out_ch: usize,
    stride: usize,
    kernel: usize,
}

/// Persistent GPU causal history state for zero-recomputation streaming 12 Hz decoding (~5.5 MB).
pub struct CodecStreamState {
    pre_conv_hist: CudaSlice<f32>,        // [512, 2]
    tfm_k_hist: Vec<CudaSlice<f32>>,      // 8 x [window - 1, qk_dim]
    tfm_v_hist: Vec<CudaSlice<f32>>,      // 8 x [window - 1, qk_dim]
    tfm_hist_len: usize,
    tfm_pos: usize,
    up_dw_hist: [CudaSlice<f32>; 2],      // 2 x [1024, 6]
    dac_pre_hist: CudaSlice<f32>,         // [1024, 6]
    dac_tc_prev: [CudaSlice<f32>; 4],     // [1536,1], [768,1], [384,1], [192,1]
    dac_res_hist: [[CudaSlice<f32>; 3]; 4], // [out_ch, 6 * dilation]
    dac_post_hist: CudaSlice<f32>,        // [96, 6]
    dac_has_prev: bool,
}

impl CodecStreamState {
    pub fn new(
        rt: &CudaRuntime,
        tfm_layers: usize,
        tfm_window: usize,
        qk_dim: usize,
        latent: usize,
    ) -> Result<Self> {
        let max_hist = tfm_window - 1;
        let mut tfm_k_hist = Vec::with_capacity(tfm_layers);
        let mut tfm_v_hist = Vec::with_capacity(tfm_layers);
        for _ in 0..tfm_layers {
            tfm_k_hist.push(rt.stream.alloc_zeros::<f32>(max_hist * qk_dim)?);
            tfm_v_hist.push(rt.stream.alloc_zeros::<f32>(max_hist * qk_dim)?);
        }
        let ch_in = [1536usize, 768, 384, 192];
        let ch_out = [768usize, 384, 192, 96];
        let dilations = [1usize, 3, 9];
        Ok(Self {
            pre_conv_hist: rt.stream.alloc_zeros::<f32>(512 * 2)?,
            tfm_k_hist,
            tfm_v_hist,
            tfm_hist_len: 0,
            tfm_pos: 0,
            up_dw_hist: [
                rt.stream.alloc_zeros::<f32>(latent * 6)?,
                rt.stream.alloc_zeros::<f32>(latent * 6)?,
            ],
            dac_pre_hist: rt.stream.alloc_zeros::<f32>(latent * 6)?,
            dac_tc_prev: [
                rt.stream.alloc_zeros::<f32>(ch_in[0])?,
                rt.stream.alloc_zeros::<f32>(ch_in[1])?,
                rt.stream.alloc_zeros::<f32>(ch_in[2])?,
                rt.stream.alloc_zeros::<f32>(ch_in[3])?,
            ],
            dac_res_hist: [
                [
                    rt.stream.alloc_zeros::<f32>(ch_out[0] * 6 * dilations[0])?,
                    rt.stream.alloc_zeros::<f32>(ch_out[0] * 6 * dilations[1])?,
                    rt.stream.alloc_zeros::<f32>(ch_out[0] * 6 * dilations[2])?,
                ],
                [
                    rt.stream.alloc_zeros::<f32>(ch_out[1] * 6 * dilations[0])?,
                    rt.stream.alloc_zeros::<f32>(ch_out[1] * 6 * dilations[1])?,
                    rt.stream.alloc_zeros::<f32>(ch_out[1] * 6 * dilations[2])?,
                ],
                [
                    rt.stream.alloc_zeros::<f32>(ch_out[2] * 6 * dilations[0])?,
                    rt.stream.alloc_zeros::<f32>(ch_out[2] * 6 * dilations[1])?,
                    rt.stream.alloc_zeros::<f32>(ch_out[2] * 6 * dilations[2])?,
                ],
                [
                    rt.stream.alloc_zeros::<f32>(ch_out[3] * 6 * dilations[0])?,
                    rt.stream.alloc_zeros::<f32>(ch_out[3] * 6 * dilations[1])?,
                    rt.stream.alloc_zeros::<f32>(ch_out[3] * 6 * dilations[2])?,
                ],
            ],
            dac_post_hist: rt.stream.alloc_zeros::<f32>(96 * 6)?,
            dac_has_prev: false,
        })
    }

    pub fn reset(&mut self, rt: &CudaRuntime) -> Result<()> {
        rt.stream.memset_zeros(&mut self.pre_conv_hist)?;
        for (k, v) in self.tfm_k_hist.iter_mut().zip(self.tfm_v_hist.iter_mut()) {
            rt.stream.memset_zeros(k)?;
            rt.stream.memset_zeros(v)?;
        }
        self.tfm_hist_len = 0;
        self.tfm_pos = 0;
        for h in &mut self.up_dw_hist {
            rt.stream.memset_zeros(h)?;
        }
        rt.stream.memset_zeros(&mut self.dac_pre_hist)?;
        for p in &mut self.dac_tc_prev {
            rt.stream.memset_zeros(p)?;
        }
        for grp in &mut self.dac_res_hist {
            for h in grp {
                rt.stream.memset_zeros(h)?;
            }
        }
        rt.stream.memset_zeros(&mut self.dac_post_hist)?;
        self.dac_has_prev = false;
        Ok(())
    }

    pub fn copy_from(&mut self, rt: &CudaRuntime, src: &CodecStreamState) -> Result<()> {
        rt.stream.memcpy_dtod(&src.pre_conv_hist, &mut self.pre_conv_hist)?;
        for l in 0..self.tfm_k_hist.len() {
            rt.stream.memcpy_dtod(&src.tfm_k_hist[l], &mut self.tfm_k_hist[l])?;
            rt.stream.memcpy_dtod(&src.tfm_v_hist[l], &mut self.tfm_v_hist[l])?;
        }
        self.tfm_hist_len = src.tfm_hist_len;
        self.tfm_pos = src.tfm_pos;
        for i in 0..2 {
            rt.stream.memcpy_dtod(&src.up_dw_hist[i], &mut self.up_dw_hist[i])?;
        }
        rt.stream.memcpy_dtod(&src.dac_pre_hist, &mut self.dac_pre_hist)?;
        for i in 0..4 {
            rt.stream.memcpy_dtod(&src.dac_tc_prev[i], &mut self.dac_tc_prev[i])?;
            for r in 0..3 {
                rt.stream.memcpy_dtod(&src.dac_res_hist[i][r], &mut self.dac_res_hist[i][r])?;
            }
        }
        rt.stream.memcpy_dtod(&src.dac_post_hist, &mut self.dac_post_hist)?;
        self.dac_has_prev = src.dac_has_prev;
        Ok(())
    }
}

pub struct CodecDecoder {
    // Stage A: RVQ (kept on CPU for fast lookup + GPU 1x1 projection)
    pub num_quantizers: usize,
    pub num_semantic: usize,
    pub num_acoustic: usize,
    pub codebook_dim: usize,
    pub vq_hidden: usize,
    sem_codebooks: Vec<Vec<f32>>,
    aco_codebooks: Vec<Vec<f32>>,
    sem_out_proj_w: CudaSlice<f16>,
    aco_out_proj_w: CudaSlice<f16>,

    // Stage B: pre_conv k=3 (512 -> 1024)
    pre_conv_w: CudaSlice<f16>,
    pre_conv_b: CudaSlice<f32>,

    // Stage C: 8L sliding-window transformer
    pub tfm_hidden: usize,
    pub tfm_latent: usize,
    pub tfm_layers: usize,
    pub tfm_n_head: usize,
    pub tfm_head_dim: usize,
    pub tfm_inter: usize,
    pub tfm_window: usize,
    pub tfm_rope_theta: f32,
    pub tfm_rms_eps: f32,
    tfm_input_proj_w: Q8SoaMatrix,
    tfm_input_proj_b: CudaSlice<f32>,
    tfm_blocks: Vec<PreTfmLayer>,
    tfm_norm: CudaSlice<f32>,
    tfm_output_proj_w: Q8SoaMatrix,
    tfm_output_proj_b: CudaSlice<f32>,

    // Stage D: 2x ConvNeXt upsample blocks (total 4x)
    upsample: [UpsampleBlock; 2],

    // Stage E: 4-stage DAC v2 (total 480x = 8*5*4*3)
    dac_pre_w: CudaSlice<f16>,
    dac_pre_b: CudaSlice<f32>,
    dac_blocks: [DacBlock; 4],
    dac_snake_post: SnakeBetaParams,
    dac_post_w: CudaSlice<f16>,
    dac_post_b: CudaSlice<f32>,

    // Reusable streaming state + cached ICL reference state snapshot
    stream_state: Option<CodecStreamState>,
    ref_state_cache: Option<CodecStreamState>,
    ref_cache_hash: Option<u64>,
}

fn load_snake(
    rt: &CudaRuntime,
    gf: &GgufFile,
    alpha_name: &str,
    beta_name: &str,
) -> Result<SnakeBetaParams> {
    let alpha = gf.tensor_to_f32_vec(alpha_name)?;
    let beta = gf.tensor_to_f32_vec(beta_name)?;
    let a: Vec<f32> = alpha.iter().map(|&x| x.exp()).collect();
    let inv_b: Vec<f32> = beta.iter().map(|&x| 1.0 / (x.exp() + 1e-9)).collect();
    Ok(SnakeBetaParams {
        a: rt.upload_f32(&a)?,
        inv_b: rt.upload_f32(&inv_b)?,
    })
}

fn fnv1a_i32_hash(data: &[i32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in data {
        for b in x.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

impl CodecDecoder {
    pub fn load(rt: &CudaRuntime, gf: &GgufFile) -> Result<Self> {
        let num_quantizers = gf.get_u32("qwen3-tts-tokenizer.decoder.num_quantizers")? as usize;
        let num_semantic =
            gf.get_u32("qwen3-tts-tokenizer.decoder.num_semantic_quantizers")? as usize;
        let num_acoustic = num_quantizers - num_semantic;
        let codebook_dim =
            gf.get_u32("qwen3-tts-tokenizer.decoder.codebook_dim_internal")? as usize;
        let vq_hidden =
            gf.get_u32("qwen3-tts-tokenizer.decoder.vector_quantization_hidden_dim")? as usize;

        let mut sem_codebooks = Vec::with_capacity(num_semantic);
        for k in 0..num_semantic {
            sem_codebooks.push(gf.tensor_to_f32_vec(&format!("tok_dec.vq_first.{k}.codebook"))?);
        }
        let mut aco_codebooks = Vec::with_capacity(num_acoustic);
        for k in 0..num_acoustic {
            aco_codebooks.push(gf.tensor_to_f32_vec(&format!("tok_dec.vq_rest.{k}.codebook"))?);
        }
        let sem_out_proj_w = rt.upload_gguf_f16(gf, "tok_dec.vq_first.output_proj.weight")?;
        let aco_out_proj_w = rt.upload_gguf_f16(gf, "tok_dec.vq_rest.output_proj.weight")?;

        let pre_conv_w = rt.upload_gguf_f16(gf, "tok_dec.pre_conv.weight")?;
        let pre_conv_b = rt.upload_gguf_f32(gf, "tok_dec.pre_conv.bias")?;

        let tfm_hidden = gf.get_u32("qwen3-tts-tokenizer.decoder.hidden_size")? as usize;
        let tfm_latent = gf.get_u32("qwen3-tts-tokenizer.decoder.latent_dim")? as usize;
        let tfm_layers = gf.get_u32("qwen3-tts-tokenizer.decoder.num_hidden_layers")? as usize;
        let tfm_n_head = gf.get_u32("qwen3-tts-tokenizer.decoder.num_attention_heads")? as usize;
        let tfm_head_dim = gf.get_u32("qwen3-tts-tokenizer.decoder.head_dim")? as usize;
        let tfm_inter = gf.get_u32("qwen3-tts-tokenizer.decoder.intermediate_size")? as usize;
        let tfm_window = gf.get_u32("qwen3-tts-tokenizer.decoder.sliding_window")? as usize;
        let tfm_rope_theta = gf.get_f32("qwen3-tts-tokenizer.decoder.rope_theta")?;
        let tfm_rms_eps = gf.get_f32("qwen3-tts-tokenizer.decoder.rms_norm_eps")?;

        let tfm_input_proj_w = rt.load_linear_q8(gf, "tok_dec.pre_tfm.input_proj.weight")?;
        let tfm_input_proj_b = rt.upload_gguf_f32(gf, "tok_dec.pre_tfm.input_proj.bias")?;
        let tfm_norm = rt.upload_gguf_f32(gf, "tok_dec.pre_tfm.norm.weight")?;
        let tfm_output_proj_w = rt.load_linear_q8(gf, "tok_dec.pre_tfm.output_proj.weight")?;
        let tfm_output_proj_b = rt.upload_gguf_f32(gf, "tok_dec.pre_tfm.output_proj.bias")?;

        let mut tfm_blocks = Vec::with_capacity(tfm_layers);
        for l in 0..tfm_layers {
            let p = format!("tok_dec.pre_tfm.blk.{l}");
            tfm_blocks.push(PreTfmLayer {
                attn_norm: rt.upload_gguf_f32(gf, &format!("{p}.attn_norm.weight"))?,
                attn_q: rt.load_linear_q8(gf, &format!("{p}.attn_q.weight"))?,
                attn_k: rt.load_linear_q8(gf, &format!("{p}.attn_k.weight"))?,
                attn_v: rt.load_linear_q8(gf, &format!("{p}.attn_v.weight"))?,
                attn_output: rt.load_linear_q8(gf, &format!("{p}.attn_output.weight"))?,
                attn_scale: rt.upload_gguf_f32(gf, &format!("{p}.attn_scale"))?,
                ffn_norm: rt.upload_gguf_f32(gf, &format!("{p}.ffn_norm.weight"))?,
                ffn_gate: rt.load_linear_q8(gf, &format!("{p}.ffn_gate.weight"))?,
                ffn_up: rt.load_linear_q8(gf, &format!("{p}.ffn_up.weight"))?,
                ffn_down: rt.load_linear_q8(gf, &format!("{p}.ffn_down.weight"))?,
                ffn_scale: rt.upload_gguf_f32(gf, &format!("{p}.ffn_scale"))?,
            });
        }

        let load_up = |i: usize| -> Result<UpsampleBlock> {
            let p = format!("tok_dec.upsample.{i}");
            Ok(UpsampleBlock {
                conv_w: rt.upload_gguf_f16(gf, &format!("{p}.conv.weight"))?,
                conv_b: rt.upload_gguf_f32(gf, &format!("{p}.conv.bias"))?,
                dwconv_w: rt.upload_gguf_f16(gf, &format!("{p}.dwconv.weight"))?,
                dwconv_b: rt.upload_gguf_f32(gf, &format!("{p}.dwconv.bias"))?,
                norm_w: rt.upload_gguf_f32(gf, &format!("{p}.norm.weight"))?,
                norm_b: rt.upload_gguf_f32(gf, &format!("{p}.norm.bias"))?,
                pwconv1_w: rt.load_linear_q8(gf, &format!("{p}.pwconv1.weight"))?,
                pwconv1_b: rt.upload_gguf_f32(gf, &format!("{p}.pwconv1.bias"))?,
                pwconv2_w: rt.load_linear_q8(gf, &format!("{p}.pwconv2.weight"))?,
                pwconv2_b: rt.upload_gguf_f32(gf, &format!("{p}.pwconv2.bias"))?,
                gamma: rt.upload_gguf_f32(gf, &format!("{p}.gamma"))?,
            })
        };
        let upsample = [load_up(0)?, load_up(1)?];

        let dac_pre_w = rt.upload_gguf_f16(gf, "tok_dec.dec.0.conv.weight")?;
        let dac_pre_b = rt.upload_gguf_f32(gf, "tok_dec.dec.0.conv.bias")?;

        let strides = [8usize, 5, 4, 3];
        let chs = [1536usize, 768, 384, 192, 96];
        let dilations = [1usize, 3, 9];

        let load_dac_block = |i: usize| -> Result<DacBlock> {
            let p = format!("tok_dec.dec.{}", i + 1);
            let load_res = |r: usize| -> Result<DacResUnit> {
                let rp = format!("{p}.res.{r}");
                Ok(DacResUnit {
                    act1: load_snake(
                        rt,
                        gf,
                        &format!("{rp}.act1.alpha"),
                        &format!("{rp}.act1.beta"),
                    )?,
                    c1w: rt.upload_gguf_f16(gf, &format!("{rp}.conv1.weight"))?,
                    c1b: rt.upload_gguf_f32(gf, &format!("{rp}.conv1.bias"))?,
                    act2: load_snake(
                        rt,
                        gf,
                        &format!("{rp}.act2.alpha"),
                        &format!("{rp}.act2.beta"),
                    )?,
                    c2w: rt.upload_gguf_f16(gf, &format!("{rp}.conv2.weight"))?,
                    c2b: rt.upload_gguf_f32(gf, &format!("{rp}.conv2.bias"))?,
                    dilation: dilations[r],
                })
            };
            Ok(DacBlock {
                snake1: load_snake(rt, gf, &format!("{p}.snake.alpha"), &format!("{p}.snake.beta"))?,
                tcw: rt.upload_gguf_f16(gf, &format!("{p}.conv_t.weight"))?,
                tcb: rt.upload_gguf_f32(gf, &format!("{p}.conv_t.bias"))?,
                res: [load_res(0)?, load_res(1)?, load_res(2)?],
                in_ch: chs[i],
                out_ch: chs[i + 1],
                stride: strides[i],
                kernel: 2 * strides[i],
            })
        };
        let dac_blocks = [
            load_dac_block(0)?,
            load_dac_block(1)?,
            load_dac_block(2)?,
            load_dac_block(3)?,
        ];

        let dac_snake_post =
            load_snake(rt, gf, "tok_dec.dec.5.snake.alpha", "tok_dec.dec.5.snake.beta")?;
        let dac_post_w = rt.upload_gguf_f16(gf, "tok_dec.dec.6.conv.weight")?;
        let dac_post_b = rt.upload_gguf_f32(gf, "tok_dec.dec.6.conv.bias")?;

        let stream_state = CodecStreamState::new(
            rt,
            tfm_layers,
            tfm_window,
            tfm_n_head * tfm_head_dim,
            tfm_latent,
        )?;

        Ok(Self {
            num_quantizers,
            num_semantic,
            num_acoustic,
            codebook_dim,
            vq_hidden,
            sem_codebooks,
            aco_codebooks,
            sem_out_proj_w,
            aco_out_proj_w,
            pre_conv_w,
            pre_conv_b,
            tfm_hidden,
            tfm_latent,
            tfm_layers,
            tfm_n_head,
            tfm_head_dim,
            tfm_inter,
            tfm_window,
            tfm_rope_theta,
            tfm_rms_eps,
            tfm_input_proj_w,
            tfm_input_proj_b,
            tfm_blocks,
            tfm_norm,
            tfm_output_proj_w,
            tfm_output_proj_b,
            upsample,
            dac_pre_w,
            dac_pre_b,
            dac_blocks,
            dac_snake_post,
            dac_post_w,
            dac_post_b,
            stream_state: Some(stream_state),
            ref_state_cache: None,
            ref_cache_hash: None,
        })
    }

    pub fn left_ctx_frames(&self) -> usize {
        2 * self.tfm_window
    }

    /// Zero-recomputation stateful streaming decode in T=32 chunks.
    pub fn decode_codes(
        &mut self,
        rt: &mut CudaRuntime,
        codes_kt: &[i32],
        t_total: usize,
    ) -> Result<Vec<f32>> {
        if t_total == 0 {
            return Ok(Vec::new());
        }
        let mut state = self.stream_state.take().expect("stream_state present");
        let res = (|| -> Result<Vec<f32>> {
            state.reset(rt)?;
            let mut out = Vec::with_capacity(t_total * TOKENIZER_HOP_LENGTH);
            let mut t0 = 0usize;
            while t0 < t_total {
                let t_len = (t_total - t0).min(STREAM_CHUNK_FRAMES);
                let mut sub = vec![0i32; self.num_quantizers * t_len];
                for k in 0..self.num_quantizers {
                    sub[k * t_len..(k + 1) * t_len]
                        .copy_from_slice(&codes_kt[k * t_total + t0..k * t_total + t0 + t_len]);
                }
                let pcm = self.decode_step_stream(rt, &mut state, &sub, t_len, true)?;
                out.extend_from_slice(&pcm);
                t0 += t_len;
            }
            Ok(out)
        })();
        self.stream_state = Some(state);
        res
    }

    /// Prime (or reset) the persistent streaming decoder state for a new utterance.
    /// Reuses cached state snapshot when `ref_codes` matches the previous reference tail.
    pub fn begin_stream(
        &mut self,
        rt: &mut CudaRuntime,
        ref_codes: Option<(&[i32], usize)>,
    ) -> Result<()> {
        let mut active_state = self.stream_state.take().expect("stream_state present");
        let res = (|| -> Result<()> {
            if let Some((rc, ref_t)) = ref_codes {
                let seed = ref_t.min(self.left_ctx_frames());
                if seed > 0 {
                    let start = ref_t - seed;
                    let mut tail = vec![0i32; self.num_quantizers * seed];
                    for k in 0..self.num_quantizers {
                        tail[k * seed..(k + 1) * seed]
                            .copy_from_slice(&rc[k * ref_t + start..k * ref_t + ref_t]);
                    }
                    let hash = fnv1a_i32_hash(&tail);
                    if self.ref_cache_hash == Some(hash) && self.ref_state_cache.is_some() {
                        active_state.copy_from(rt, self.ref_state_cache.as_ref().unwrap())?;
                    } else {
                        active_state.reset(rt)?;
                        let mut t0 = 0usize;
                        while t0 < seed {
                            let t_len = (seed - t0).min(STREAM_CHUNK_FRAMES);
                            let mut sub = vec![0i32; self.num_quantizers * t_len];
                            for k in 0..self.num_quantizers {
                                sub[k * t_len..(k + 1) * t_len]
                                    .copy_from_slice(&tail[k * seed + t0..k * seed + t0 + t_len]);
                            }
                            let _ =
                                self.decode_step_stream(rt, &mut active_state, &sub, t_len, false)?;
                            t0 += t_len;
                        }
                        if self.ref_state_cache.is_none() {
                            self.ref_state_cache = Some(CodecStreamState::new(
                                rt,
                                self.tfm_layers,
                                self.tfm_window,
                                self.tfm_n_head * self.tfm_head_dim,
                                self.tfm_latent,
                            )?);
                        }
                        self.ref_state_cache
                            .as_mut()
                            .unwrap()
                            .copy_from(rt, &active_state)?;
                        self.ref_cache_hash = Some(hash);
                    }
                } else {
                    active_state.reset(rt)?;
                }
            } else {
                active_state.reset(rt)?;
            }
            Ok(())
        })();
        self.stream_state = Some(active_state);
        res
    }

    /// Incrementally decode newly generated frames `[T, 16]` using the persistent stream state.
    pub fn decode_stream_frames(
        &mut self,
        rt: &mut CudaRuntime,
        frames: &[[i32; 16]],
    ) -> Result<Vec<f32>> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let mut state = self.stream_state.take().expect("stream_state present");
        let res = (|| -> Result<Vec<f32>> {
            let mut out = Vec::with_capacity(frames.len() * TOKENIZER_HOP_LENGTH);
            for chunk in frames.chunks(STREAM_CHUNK_FRAMES) {
                let t_len = chunk.len();
                let mut sub = vec![0i32; self.num_quantizers * t_len];
                for k in 0..self.num_quantizers {
                    let row = &mut sub[k * t_len..(k + 1) * t_len];
                    for (ti, frame) in chunk.iter().enumerate() {
                        row[ti] = frame[k];
                    }
                }
                let pcm = self.decode_step_stream(rt, &mut state, &sub, t_len, true)?;
                out.extend_from_slice(&pcm);
            }
            Ok(out)
        })();
        self.stream_state = Some(state);
        res
    }

    /// Decode generated codes with optional ICL reference priming and persistent state snapshot cache.
    pub fn decode_with_icl_ref(
        &mut self,
        rt: &mut CudaRuntime,
        ref_codes: Option<(&[i32], usize)>,
        gen_codes_kt: &[i32],
        t_gen: usize,
    ) -> Result<Vec<f32>> {
        if t_gen == 0 {
            return Ok(Vec::new());
        }

        self.begin_stream(rt, ref_codes)?;

        let mut active_state = self.stream_state.take().expect("stream_state present");
        let res = (|| -> Result<Vec<f32>> {
            let mut out = Vec::with_capacity(t_gen * TOKENIZER_HOP_LENGTH);
            let mut t0 = 0usize;
            while t0 < t_gen {
                let t_len = (t_gen - t0).min(STREAM_CHUNK_FRAMES);
                let mut sub = vec![0i32; self.num_quantizers * t_len];
                for k in 0..self.num_quantizers {
                    sub[k * t_len..(k + 1) * t_len]
                        .copy_from_slice(&gen_codes_kt[k * t_gen + t0..k * t_gen + t0 + t_len]);
                }
                let pcm = self.decode_step_stream(rt, &mut active_state, &sub, t_len, true)?;
                out.extend_from_slice(&pcm);
                t0 += t_len;
            }
            Ok(out)
        })();
        self.stream_state = Some(active_state);
        res
    }

    fn decode_step_stream(
        &self,
        rt: &mut CudaRuntime,
        state: &mut CodecStreamState,
        codes_kt: &[i32],
        t: usize,
        emit_audio: bool,
    ) -> Result<Vec<f32>> {
        let dim = self.codebook_dim; // 256
        let vqh = self.vq_hidden; // 512

        // Stage A: RVQ codebook gather & sum on CPU -> [T, 256] row-major
        let mut sem_sum = vec![0.0f32; t * dim];
        for k in 0..self.num_semantic {
            let cb = &self.sem_codebooks[k];
            for ti in 0..t {
                let code = codes_kt[k * t + ti] as usize;
                let row = &cb[code * dim..(code + 1) * dim];
                let dst = &mut sem_sum[ti * dim..(ti + 1) * dim];
                for d in 0..dim {
                    dst[d] += row[d];
                }
            }
        }
        let mut aco_sum = vec![0.0f32; t * dim];
        for k in 0..self.num_acoustic {
            let cb = &self.aco_codebooks[k];
            let kc = self.num_semantic + k;
            for ti in 0..t {
                let code = codes_kt[kc * t + ti] as usize;
                let row = &cb[code * dim..(code + 1) * dim];
                let dst = &mut aco_sum[ti * dim..(ti + 1) * dim];
                for d in 0..dim {
                    dst[d] += row[d];
                }
            }
        }

        let sem_f32 = rt.upload_f32(&sem_sum)?;
        let aco_f32 = rt.upload_f32(&aco_sum)?;
        let mut sem_f16 = unsafe { rt.stream.alloc::<f16>(t * dim)? };
        let mut aco_f16 = unsafe { rt.stream.alloc::<f16>(t * dim)? };
        ops::f32_to_f16(rt, &sem_f32, &mut sem_f16, t * dim)?;
        ops::f32_to_f16(rt, &aco_f32, &mut aco_f16, t * dim)?;
        let mut h_sem = unsafe { rt.stream.alloc::<f32>(t * vqh)? };
        let mut h_aco = unsafe { rt.stream.alloc::<f32>(t * vqh)? };
        ops::gemm_f16_to_f32(
            &rt.kernels,
            &rt.stream,
            ops::GemmOp::T,
            ops::GemmOp::N,
            vqh as i32,
            t as i32,
            dim as i32,
            &self.sem_out_proj_w,
            dim as i32,
            &sem_f16,
            dim as i32,
            &mut h_sem,
            vqh as i32,
        )?;
        ops::gemm_f16_to_f32(
            &rt.kernels,
            &rt.stream,
            ops::GemmOp::T,
            ops::GemmOp::N,
            vqh as i32,
            t as i32,
            dim as i32,
            &self.aco_out_proj_w,
            dim as i32,
            &aco_f16,
            dim as i32,
            &mut h_aco,
            vqh as i32,
        )?;
        let mut rvq_tc = unsafe { rt.stream.alloc::<f32>(t * vqh)? };
        ops::add_f32(rt, &h_sem, &h_aco, &mut rvq_tc, t * vqh)?;
        let mut rvq_ct = unsafe { rt.stream.alloc::<f32>(vqh * t)? };
        ops::transpose_2d_f32(rt, &rvq_tc, &mut rvq_ct, t, vqh)?;

        // Stage B: stateful pre_conv k=3, d=1 (512 -> 1024)
        let latent = self.tfm_latent;
        let mut pre_ct = unsafe { rt.stream.alloc::<f32>(latent * t)? };
        ops::conv1d_causal_stateful_f16(
            rt,
            &mut state.pre_conv_hist,
            2,
            &rvq_ct,
            &self.pre_conv_w,
            &self.pre_conv_b,
            &mut pre_ct,
            vqh,
            latent,
            t,
            3,
            1,
        )?;
        let mut tfm_in = unsafe { rt.stream.alloc::<f32>(t * latent)? };
        ops::transpose_2d_f32(rt, &pre_ct, &mut tfm_in, latent, t)?;

        // Stage C: stateful 8L sliding-window transformer
        let hid = self.tfm_hidden;
        let qk_dim = self.tfm_n_head * self.tfm_head_dim;
        let inter = self.tfm_inter;
        let scale = 1.0f32 / (self.tfm_head_dim as f32).sqrt();
        let hist_len = state.tfm_hist_len;
        let full_len = hist_len + t;
        let new_hist_len = full_len.min(self.tfm_window - 1);
        let hist_start = full_len - new_hist_len;

        let mut x = unsafe { rt.stream.alloc::<f32>(t * hid)? };
        ops::linear_q8_soa(
            rt,
            &self.tfm_input_proj_w,
            &tfm_in,
            Some(&self.tfm_input_proj_b),
            &mut x,
            t,
        )?;
        let mut norm = unsafe { rt.stream.alloc::<f32>(t * hid)? };
        let mut q = unsafe { rt.stream.alloc::<f32>(t * qk_dim)? };
        let mut k = unsafe { rt.stream.alloc::<f32>(t * qk_dim)? };
        let mut v = unsafe { rt.stream.alloc::<f32>(t * qk_dim)? };
        let mut k_full = unsafe { rt.stream.alloc::<f32>(full_len * qk_dim)? };
        let mut v_full = unsafe { rt.stream.alloc::<f32>(full_len * qk_dim)? };
        let mut attn = unsafe { rt.stream.alloc::<f32>(t * qk_dim)? };
        let mut proj = unsafe { rt.stream.alloc::<f32>(t * hid)? };
        let mut res = unsafe { rt.stream.alloc::<f32>(t * hid)? };
        let mut gate = unsafe { rt.stream.alloc::<f32>(t * inter)? };
        let mut up = unsafe { rt.stream.alloc::<f32>(t * inter)? };
        let mut mid = unsafe { rt.stream.alloc::<f32>(t * inter)? };

        let use_f16_share = t > 2;
        for l in 0..self.tfm_layers {
            let blk = &self.tfm_blocks[l];
            ops::rms_norm_f32(rt, &x, &blk.attn_norm, &mut norm, t, hid, self.tfm_rms_eps)?;
            if use_f16_share {
                ops::cast_x_to_f16_scratch(rt, &norm, t * hid)?;
                ops::linear_q8_soa_from_f16_x(rt, &blk.attn_q, None, &mut q, t)?;
                ops::linear_q8_soa_from_f16_x(rt, &blk.attn_k, None, &mut k, t)?;
                ops::linear_q8_soa_from_f16_x(rt, &blk.attn_v, None, &mut v, t)?;
            } else {
                ops::linear_q8_soa(rt, &blk.attn_q, &norm, None, &mut q, t)?;
                ops::linear_q8_soa(rt, &blk.attn_k, &norm, None, &mut k, t)?;
                ops::linear_q8_soa(rt, &blk.attn_v, &norm, None, &mut v, t)?;
            }
            ops::qk_norm_rope_neox_f32(
                rt,
                &mut q,
                &mut k,
                None,
                None,
                t,
                self.tfm_n_head,
                self.tfm_n_head,
                self.tfm_head_dim,
                state.tfm_pos,
                self.tfm_rope_theta,
                self.tfm_rms_eps,
            )?;

            if hist_len > 0 {
                let kh_src = state.tfm_k_hist[l].slice(0..hist_len * qk_dim);
                let vh_src = state.tfm_v_hist[l].slice(0..hist_len * qk_dim);
                let mut kh_dst = k_full.slice_mut(0..hist_len * qk_dim);
                let mut vh_dst = v_full.slice_mut(0..hist_len * qk_dim);
                rt.stream.memcpy_dtod(&kh_src, &mut kh_dst)?;
                rt.stream.memcpy_dtod(&vh_src, &mut vh_dst)?;
            }
            {
                let mut k_dst = k_full.slice_mut(hist_len * qk_dim..full_len * qk_dim);
                let mut v_dst = v_full.slice_mut(hist_len * qk_dim..full_len * qk_dim);
                rt.stream.memcpy_dtod(&k, &mut k_dst)?;
                rt.stream.memcpy_dtod(&v, &mut v_dst)?;
            }

            ops::causal_sliding_attention_f32_hist(
                rt,
                &q,
                &k_full,
                &v_full,
                &mut attn,
                hist_len,
                t,
                self.tfm_n_head,
                self.tfm_window,
                scale,
            )?;

            // Update rolling K/V history
            {
                let k_tail = k_full.slice(hist_start * qk_dim..full_len * qk_dim);
                let v_tail = v_full.slice(hist_start * qk_dim..full_len * qk_dim);
                let mut kh_dst = state.tfm_k_hist[l].slice_mut(0..new_hist_len * qk_dim);
                let mut vh_dst = state.tfm_v_hist[l].slice_mut(0..new_hist_len * qk_dim);
                rt.stream.memcpy_dtod(&k_tail, &mut kh_dst)?;
                rt.stream.memcpy_dtod(&v_tail, &mut vh_dst)?;
            }

            ops::linear_q8_soa(rt, &blk.attn_output, &attn, None, &mut proj, t)?;
            ops::add_scaled_residual_f32(rt, &x, &proj, &blk.attn_scale, &mut res, t, hid)?;
            std::mem::swap(&mut x, &mut res);

            ops::rms_norm_f32(rt, &x, &blk.ffn_norm, &mut norm, t, hid, self.tfm_rms_eps)?;
            if use_f16_share {
                ops::cast_x_to_f16_scratch(rt, &norm, t * hid)?;
                ops::linear_q8_soa_from_f16_x(rt, &blk.ffn_gate, None, &mut gate, t)?;
                ops::linear_q8_soa_from_f16_x(rt, &blk.ffn_up, None, &mut up, t)?;
            } else {
                ops::linear_q8_soa(rt, &blk.ffn_gate, &norm, None, &mut gate, t)?;
                ops::linear_q8_soa(rt, &blk.ffn_up, &norm, None, &mut up, t)?;
            }
            ops::swiglu_f32(rt, &gate, &up, &mut mid, t * inter)?;
            ops::linear_q8_soa(rt, &blk.ffn_down, &mid, None, &mut proj, t)?;
            ops::add_scaled_residual_f32(rt, &x, &proj, &blk.ffn_scale, &mut res, t, hid)?;
            std::mem::swap(&mut x, &mut res);
        }
        state.tfm_hist_len = new_hist_len;
        state.tfm_pos += t;

        ops::rms_norm_f32(rt, &x, &self.tfm_norm, &mut norm, t, hid, self.tfm_rms_eps)?;
        let mut tfm_out_tc = unsafe { rt.stream.alloc::<f32>(t * latent)? };
        ops::linear_q8_soa(
            rt,
            &self.tfm_output_proj_w,
            &norm,
            Some(&self.tfm_output_proj_b),
            &mut tfm_out_tc,
            t,
        )?;
        let mut cur_ct = unsafe { rt.stream.alloc::<f32>(latent * t)? };
        ops::transpose_2d_f32(rt, &tfm_out_tc, &mut cur_ct, t, latent)?;
        let mut cur_t = t;

        // Stage D: 2x (CausalTransConv k=2,s=2 [stateless!] + stateful ConvNeXt)
        for (i, upb) in self.upsample.iter().enumerate() {
            let next_t = cur_t * 2;
            let mut up_ct = unsafe { rt.stream.alloc::<f32>(latent * next_t)? };
            ops::transconv1d_causal_f16(
                rt,
                &cur_ct,
                &upb.conv_w,
                &upb.conv_b,
                &mut up_ct,
                latent,
                latent,
                cur_t,
                2,
                2,
            )?;

            let mut dw_ct = unsafe { rt.stream.alloc::<f32>(latent * next_t)? };
            ops::dwconv1d_causal_k7_stateful_f32(
                rt,
                &mut state.up_dw_hist[i],
                &up_ct,
                &upb.dwconv_w,
                &upb.dwconv_b,
                &mut dw_ct,
                latent,
                next_t,
            )?;
            let mut dw_tc = unsafe { rt.stream.alloc::<f32>(next_t * latent)? };
            ops::transpose_2d_f32(rt, &dw_ct, &mut dw_tc, latent, next_t)?;

            let mut ln_tc = unsafe { rt.stream.alloc::<f32>(next_t * latent)? };
            ops::layer_norm_f32(
                rt,
                &dw_tc,
                &upb.norm_w,
                &upb.norm_b,
                &mut ln_tc,
                next_t,
                latent,
                1e-6,
            )?;

            let mut pw1 = unsafe { rt.stream.alloc::<f32>(next_t * (latent * 4))? };
            ops::linear_q8_soa(rt, &upb.pwconv1_w, &ln_tc, Some(&upb.pwconv1_b), &mut pw1, next_t)?;
            ops::gelu_tanh_f32(rt, &mut pw1, next_t * (latent * 4))?;

            let mut pw2 = unsafe { rt.stream.alloc::<f32>(next_t * latent)? };
            ops::linear_q8_soa(rt, &upb.pwconv2_w, &pw1, Some(&upb.pwconv2_b), &mut pw2, next_t)?;

            let mut res_tc = unsafe { rt.stream.alloc::<f32>(next_t * latent)? };
            ops::transpose_2d_f32(rt, &up_ct, &mut res_tc, latent, next_t)?;
            let mut out_tc = unsafe { rt.stream.alloc::<f32>(next_t * latent)? };
            ops::add_scaled_residual_f32(rt, &res_tc, &pw2, &upb.gamma, &mut out_tc, next_t, latent)?;
            ops::transpose_2d_f32(rt, &out_tc, &mut up_ct, next_t, latent)?;

            cur_ct = up_ct;
            cur_t = next_t;
        }

        // Stage E: stateful DAC v2
        let mut h_ct = {
            let mut y = unsafe { rt.stream.alloc::<f32>(1536 * cur_t)? };
            ops::conv1d_causal_stateful_f16(
                rt,
                &mut state.dac_pre_hist,
                6,
                &cur_ct,
                &self.dac_pre_w,
                &self.dac_pre_b,
                &mut y,
                1024,
                1536,
                cur_t,
                7,
                1,
            )?;
            y
        };
        drop(cur_ct);

        for (bi, blk) in self.dac_blocks.iter().enumerate() {
            let mut act = unsafe { rt.stream.alloc::<f32>(blk.in_ch * cur_t)? };
            ops::snake_beta_f32(
                rt,
                &h_ct,
                &blk.snake1.a,
                &blk.snake1.inv_b,
                &mut act,
                blk.in_ch,
                cur_t,
            )?;
            drop(h_ct);

            let next_t = cur_t * blk.stride;
            let mut y = unsafe { rt.stream.alloc::<f32>(blk.out_ch * next_t)? };
            ops::transconv1d_causal_stateful_f16(
                rt,
                &mut state.dac_tc_prev[bi],
                state.dac_has_prev,
                &act,
                &blk.tcw,
                &blk.tcb,
                &mut y,
                blk.in_ch,
                blk.out_ch,
                cur_t,
                blk.kernel,
                blk.stride,
            )?;
            drop(act);

            let c = blk.out_ch;
            let mut tmp1 = unsafe { rt.stream.alloc::<f32>(c * next_t)? };
            let mut tmp2 = unsafe { rt.stream.alloc::<f32>(c * next_t)? };

            for (ri, ru) in blk.res.iter().enumerate() {
                let hist_len = 6 * ru.dilation;
                ops::snake_beta_f32(rt, &y, &ru.act1.a, &ru.act1.inv_b, &mut tmp1, c, next_t)?;
                ops::conv1d_causal_stateful_f16(
                    rt,
                    &mut state.dac_res_hist[bi][ri],
                    hist_len,
                    &tmp1,
                    &ru.c1w,
                    &ru.c1b,
                    &mut tmp2,
                    c,
                    c,
                    next_t,
                    7,
                    ru.dilation,
                )?;
                ops::snake_beta_f32(rt, &tmp2, &ru.act2.a, &ru.act2.inv_b, &mut tmp1, c, next_t)?;
                ops::conv1d_causal_f16(
                    rt,
                    &tmp1,
                    &ru.c2w,
                    &ru.c2b,
                    &mut tmp2,
                    c,
                    c,
                    next_t,
                    1,
                    1,
                )?;
                ops::add_f32(rt, &y, &tmp2, &mut tmp1, c * next_t)?;
                std::mem::swap(&mut y, &mut tmp1);
            }

            drop(tmp1);
            drop(tmp2);
            h_ct = y;
            cur_t = next_t;
        }

        state.dac_has_prev = true;

        // Always update dac_post_hist so future streaming chunks stay bit-exact!
        let mut act = unsafe { rt.stream.alloc::<f32>(96 * cur_t)? };
        ops::snake_beta_f32(
            rt,
            &h_ct,
            &self.dac_snake_post.a,
            &self.dac_snake_post.inv_b,
            &mut act,
            96,
            cur_t,
        )?;
        drop(h_ct);

        if !emit_audio {
            ops::update_conv_hist_f32(rt, &mut state.dac_post_hist, &act, 96, 6, cur_t)?;
            return Ok(Vec::new());
        }

        let mut audio_dev = unsafe { rt.stream.alloc::<f32>(cur_t)? };
        ops::conv1d_causal_stateful_f16(
            rt,
            &mut state.dac_post_hist,
            6,
            &act,
            &self.dac_post_w,
            &self.dac_post_b,
            &mut audio_dev,
            96,
            1,
            cur_t,
            7,
            1,
        )?;
        ops::clamp_f32(rt, &mut audio_dev, cur_t, -1.0, 1.0)?;

        Ok(rt.stream.clone_dtoh(&audio_dev)?)
    }
}
