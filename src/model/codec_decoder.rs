use crate::cuda::ops;
use crate::cuda::{CudaRuntime, Q8SoaMatrix};
use crate::gguf::GgufFile;
use anyhow::Result;
use cudarc::driver::CudaSlice;
use half::f16;

pub const TOKENIZER_SAMPLE_RATE: u32 = 24_000;
pub const TOKENIZER_HOP_LENGTH: usize = 1920;
const STREAM_CHUNK_FRAMES: usize = 16;
const DAC_PRIME_TAIL_FRAMES: usize = 12;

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

/// Persistent GPU causal history state for zero-recomputation streaming 12 Hz decoding (~3.5 MB).
pub struct CodecStreamState {
    pre_conv_hist: CudaSlice<f32>,          // [512, 2]
    tfm_k_ring: Vec<CudaSlice<f16>>,        // 8 x [ring_cap, qk_dim] FP16 ring buffer
    tfm_v_ring: Vec<CudaSlice<f16>>,        // 8 x [ring_cap, qk_dim] FP16 ring buffer
    tfm_ring_mask: usize,
    tfm_pos: usize,
    up_dw_hist: [CudaSlice<f32>; 2],        // 2 x [1024, 6]
    dac_pre_hist: CudaSlice<f32>,           // [1024, 6]
    dac_tc_prev: [CudaSlice<f32>; 4],       // [1536,1], [768,1], [384,1], [192,1]
    dac_res_hist: [[CudaSlice<f32>; 3]; 4], // [out_ch, 6 * dilation]
    dac_post_hist: CudaSlice<f32>,          // [96, 6]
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
        let ring_cap = (tfm_window + STREAM_CHUNK_FRAMES).next_power_of_two();
        let mut tfm_k_ring = Vec::with_capacity(tfm_layers);
        let mut tfm_v_ring = Vec::with_capacity(tfm_layers);
        for _ in 0..tfm_layers {
            tfm_k_ring.push(unsafe { rt.stream.alloc::<f16>(ring_cap * qk_dim)? });
            tfm_v_ring.push(unsafe { rt.stream.alloc::<f16>(ring_cap * qk_dim)? });
        }
        let ch_in = [1536usize, 768, 384, 192];
        let ch_out = [768usize, 384, 192, 96];
        let dilations = [1usize, 3, 9];
        Ok(Self {
            pre_conv_hist: rt.stream.alloc_zeros::<f32>(512 * 2)?,
            tfm_k_ring,
            tfm_v_ring,
            tfm_ring_mask: ring_cap - 1,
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
        // tfm_k_ring / tfm_v_ring need no zeroing: resetting tfm_pos=0 bounds attention to >= 0.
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
        for l in 0..self.tfm_k_ring.len() {
            rt.stream.memcpy_dtod(&src.tfm_k_ring[l], &mut self.tfm_k_ring[l])?;
            rt.stream.memcpy_dtod(&src.tfm_v_ring[l], &mut self.tfm_v_ring[l])?;
        }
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

/// Reusable ping-pong GPU workspace eliminating ~58 stream allocations per decoded chunk.
struct CodecWorkspace {
    codes_dev: CudaSlice<i32>,
    rvq_f16: CudaSlice<f16>,
    tfm_x: CudaSlice<f32>,
    tfm_norm: CudaSlice<f32>,
    tfm_q: CudaSlice<f32>,
    tfm_k: CudaSlice<f32>,
    tfm_v: CudaSlice<f32>,
    tfm_attn: CudaSlice<f32>,
    tfm_proj: CudaSlice<f32>,
    tfm_res: CudaSlice<f32>,
    tfm_gate: CudaSlice<f32>,
    tfm_up: CudaSlice<f32>,
    tfm_mid: CudaSlice<f32>,
    buf_a: CudaSlice<f32>,
    buf_b: CudaSlice<f32>,
    buf_c: CudaSlice<f32>,
    max_t_tfm: usize,
    max_dac_elems: usize,
}

impl CodecWorkspace {
    fn new(rt: &CudaRuntime, num_q: usize, cb_dim: usize) -> Result<Self> {
        let one_f32 = || unsafe { rt.stream.alloc::<f32>(1) };
        Ok(Self {
            codes_dev: unsafe { rt.stream.alloc::<i32>(num_q * 1)? },
            rvq_f16: unsafe { rt.stream.alloc::<f16>(cb_dim)? },
            tfm_x: one_f32()?,
            tfm_norm: one_f32()?,
            tfm_q: one_f32()?,
            tfm_k: one_f32()?,
            tfm_v: one_f32()?,
            tfm_attn: one_f32()?,
            tfm_proj: one_f32()?,
            tfm_res: one_f32()?,
            tfm_gate: one_f32()?,
            tfm_up: one_f32()?,
            tfm_mid: one_f32()?,
            buf_a: one_f32()?,
            buf_b: one_f32()?,
            buf_c: one_f32()?,
            max_t_tfm: 0,
            max_dac_elems: 0,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_tfm(
        &mut self,
        rt: &CudaRuntime,
        t: usize,
        num_q: usize,
        cb_dim: usize,
        vq_h: usize,
        latent: usize,
        hid: usize,
        qk_dim: usize,
        inter: usize,
    ) -> Result<()> {
        if t > self.max_t_tfm {
            self.codes_dev = unsafe { rt.stream.alloc::<i32>(num_q * t)? };
            self.rvq_f16 = unsafe { rt.stream.alloc::<f16>(t * cb_dim)? };
            self.tfm_x = unsafe { rt.stream.alloc::<f32>(t * hid)? };
            self.tfm_norm = unsafe { rt.stream.alloc::<f32>(t * hid)? };
            self.tfm_q = unsafe { rt.stream.alloc::<f32>(t * qk_dim)? };
            self.tfm_k = unsafe { rt.stream.alloc::<f32>(t * qk_dim)? };
            self.tfm_v = unsafe { rt.stream.alloc::<f32>(t * qk_dim)? };
            self.tfm_attn = unsafe { rt.stream.alloc::<f32>(t * qk_dim)? };
            self.tfm_proj = unsafe { rt.stream.alloc::<f32>(t * hid)? };
            self.tfm_res = unsafe { rt.stream.alloc::<f32>(t * hid)? };
            self.tfm_gate = unsafe { rt.stream.alloc::<f32>(t * inter)? };
            self.tfm_up = unsafe { rt.stream.alloc::<f32>(t * inter)? };
            self.tfm_mid = unsafe { rt.stream.alloc::<f32>(t * inter)? };
            self.max_t_tfm = t;
        }
        let min_stage = (t * latent).max(t * vq_h);
        if min_stage > self.max_dac_elems {
            self.buf_a = unsafe { rt.stream.alloc::<f32>(min_stage)? };
            self.buf_b = unsafe { rt.stream.alloc::<f32>(min_stage)? };
            self.buf_c = unsafe { rt.stream.alloc::<f32>(min_stage)? };
            self.max_dac_elems = min_stage;
        }
        Ok(())
    }

    fn ensure_dac(&mut self, rt: &CudaRuntime, t: usize, latent: usize) -> Result<()> {
        let needed = (96 * 1920 * t)
            .max(192 * 640 * t)
            .max(384 * 160 * t)
            .max(768 * 32 * t)
            .max(1536 * 4 * t)
            .max(latent * 16 * t);
        if needed > self.max_dac_elems {
            self.buf_a = unsafe { rt.stream.alloc::<f32>(needed)? };
            self.buf_b = unsafe { rt.stream.alloc::<f32>(needed)? };
            self.buf_c = unsafe { rt.stream.alloc::<f32>(needed)? };
            self.max_dac_elems = needed;
        }
        Ok(())
    }
}

pub struct CodecDecoder {
    // Stage A: RVQ codebooks resident on GPU in FP16 (saves 16 MiB unified RAM vs F32 CPU copies)
    pub num_quantizers: usize,
    pub num_semantic: usize,
    pub num_acoustic: usize,
    pub codebook_dim: usize,
    pub vq_hidden: usize,
    pub cb_size: usize,
    sem_codebooks_f16: CudaSlice<f16>,
    aco_codebooks_f16: CudaSlice<f16>,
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

    // Reusable streaming state + workspace + cached ICL reference state snapshot
    stream_state: Option<CodecStreamState>,
    ref_state_cache: Option<CodecStreamState>,
    ref_cache_hash: Option<u64>,
    ws: Option<CodecWorkspace>,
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

        let mut sem_cb_host = Vec::new();
        let mut cb_size = 0usize;
        for k in 0..num_semantic {
            let v = gf.tensor_to_f16_vec(&format!("tok_dec.vq_first.{k}.codebook"))?;
            if k == 0 {
                cb_size = v.len() / codebook_dim;
            }
            sem_cb_host.extend_from_slice(&v);
        }
        let sem_codebooks_f16 = rt.upload_f16(&sem_cb_host)?;
        drop(sem_cb_host);

        let mut aco_cb_host = Vec::new();
        for k in 0..num_acoustic {
            let v = gf.tensor_to_f16_vec(&format!("tok_dec.vq_rest.{k}.codebook"))?;
            aco_cb_host.extend_from_slice(&v);
        }
        let aco_codebooks_f16 = rt.upload_f16(&aco_cb_host)?;
        drop(aco_cb_host);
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
        let ws = CodecWorkspace::new(rt, num_quantizers, codebook_dim)?;

        Ok(Self {
            num_quantizers,
            num_semantic,
            num_acoustic,
            codebook_dim,
            vq_hidden,
            cb_size,
            sem_codebooks_f16,
            aco_codebooks_f16,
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
            ws: Some(ws),
        })
    }

    pub fn left_ctx_frames(&self) -> usize {
        2 * self.tfm_window
    }

    /// Zero-recomputation stateful streaming decode in T=16 chunks.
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
        let mut ws = self.ws.take().expect("ws present");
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
                let pcm = self.decode_step_stream(rt, &mut state, &mut ws, &sub, t_len, true, true)?;
                out.extend_from_slice(&pcm);
                t0 += t_len;
            }
            Ok(out)
        })();
        self.stream_state = Some(state);
        self.ws = Some(ws);
        res
    }

    /// Prime (or reset) the persistent streaming decoder state for a new utterance.
    /// Reuses cached state snapshot when `ref_codes` matches the previous reference tail.
    /// On cache miss, skips Stage D/E for frames older than the 12-frame causal receptive field.
    pub fn begin_stream(
        &mut self,
        rt: &mut CudaRuntime,
        ref_codes: Option<(&[i32], usize)>,
    ) -> Result<()> {
        let mut active_state = self.stream_state.take().expect("stream_state present");
        let mut ws = self.ws.take().expect("ws present");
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
                        let dac_tail = seed.min(DAC_PRIME_TAIL_FRAMES);
                        let tfm_only = seed - dac_tail;
                        let mut t0 = 0usize;
                        while t0 < tfm_only {
                            let t_len = (tfm_only - t0).min(STREAM_CHUNK_FRAMES);
                            let mut sub = vec![0i32; self.num_quantizers * t_len];
                            for k in 0..self.num_quantizers {
                                sub[k * t_len..(k + 1) * t_len]
                                    .copy_from_slice(&tail[k * seed + t0..k * seed + t0 + t_len]);
                            }
                            let _ = self.decode_step_stream(
                                rt,
                                &mut active_state,
                                &mut ws,
                                &sub,
                                t_len,
                                false,
                                false,
                            )?;
                            t0 += t_len;
                        }
                        if dac_tail > 0 {
                            let mut sub = vec![0i32; self.num_quantizers * dac_tail];
                            for k in 0..self.num_quantizers {
                                sub[k * dac_tail..(k + 1) * dac_tail].copy_from_slice(
                                    &tail[k * seed + tfm_only..k * seed + seed],
                                );
                            }
                            let _ = self.decode_step_stream(
                                rt,
                                &mut active_state,
                                &mut ws,
                                &sub,
                                dac_tail,
                                true,
                                false,
                            )?;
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
        self.ws = Some(ws);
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
        let mut ws = self.ws.take().expect("ws present");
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
                let pcm = self.decode_step_stream(rt, &mut state, &mut ws, &sub, t_len, true, true)?;
                out.extend_from_slice(&pcm);
            }
            Ok(out)
        })();
        self.stream_state = Some(state);
        self.ws = Some(ws);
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
        let mut ws = self.ws.take().expect("ws present");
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
                let pcm =
                    self.decode_step_stream(rt, &mut active_state, &mut ws, &sub, t_len, true, true)?;
                out.extend_from_slice(&pcm);
                t0 += t_len;
            }
            Ok(out)
        })();
        self.stream_state = Some(active_state);
        self.ws = Some(ws);
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_step_stream(
        &self,
        rt: &mut CudaRuntime,
        state: &mut CodecStreamState,
        ws: &mut CodecWorkspace,
        codes_kt: &[i32],
        t: usize,
        run_upsample_dac: bool,
        emit_audio: bool,
    ) -> Result<Vec<f32>> {
        let dim = self.codebook_dim; // 256
        let vqh = self.vq_hidden; // 512
        let latent = self.tfm_latent;
        let hid = self.tfm_hidden;
        let qk_dim = self.tfm_n_head * self.tfm_head_dim;
        let inter = self.tfm_inter;

        ws.ensure_tfm(
            rt,
            t,
            self.num_quantizers,
            dim,
            vqh,
            latent,
            hid,
            qk_dim,
            inter,
        )?;
        if run_upsample_dac {
            ws.ensure_dac(rt, t, latent)?;
        }

        // Stage A: GPU FP16 RVQ codebook gather + sum + 1x1 projection (no CPU loops).
        {
            let mut dst = ws.codes_dev.slice_mut(0..self.num_quantizers * t);
            rt.stream.memcpy_htod(codes_kt, &mut dst)?;
        }
        {
            let sem_codes = ws.codes_dev.slice(0..self.num_semantic * t);
            ops::rvq_gather_sum_f16(
                rt,
                &self.sem_codebooks_f16,
                &sem_codes,
                &mut ws.rvq_f16,
                self.num_semantic,
                self.cb_size,
                t,
                dim,
            )?;
        }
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
            &ws.rvq_f16,
            dim as i32,
            &mut ws.buf_a,
            vqh as i32,
        )?;
        {
            let aco_codes = ws.codes_dev.slice(self.num_semantic * t..self.num_quantizers * t);
            ops::rvq_gather_sum_f16(
                rt,
                &self.aco_codebooks_f16,
                &aco_codes,
                &mut ws.rvq_f16,
                self.num_acoustic,
                self.cb_size,
                t,
                dim,
            )?;
        }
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
            &ws.rvq_f16,
            dim as i32,
            &mut ws.buf_b,
            vqh as i32,
        )?;
        ops::add_f32(rt, &ws.buf_a, &ws.buf_b, &mut ws.buf_c, t * vqh)?;
        ops::transpose_2d_f32(rt, &ws.buf_c, &mut ws.buf_a, t, vqh)?;

        // Stage B: stateful pre_conv k=3, d=1 (512 -> 1024)
        ops::conv1d_causal_stateful_f16(
            rt,
            &mut state.pre_conv_hist,
            2,
            &ws.buf_a,
            &self.pre_conv_w,
            &self.pre_conv_b,
            &mut ws.buf_b,
            vqh,
            latent,
            t,
            3,
            1,
        )?;
        ops::transpose_2d_f32(rt, &ws.buf_b, &mut ws.buf_a, latent, t)?;

        // Stage C: stateful 8L sliding-window transformer with FP16 ring-buffer KV cache
        // (zero memcpy_dtod calls; always uses W8A16 WMMA for universal chunk-size parity).
        let scale = 1.0f32 / (self.tfm_head_dim as f32).sqrt();
        ops::linear_q8_soa_wmma(
            rt,
            &self.tfm_input_proj_w,
            &ws.buf_a,
            Some(&self.tfm_input_proj_b),
            &mut ws.tfm_x,
            t,
        )?;

        for l in 0..self.tfm_layers {
            let blk = &self.tfm_blocks[l];
            ops::rms_norm_f32(
                rt,
                &ws.tfm_x,
                &blk.attn_norm,
                &mut ws.tfm_norm,
                t,
                hid,
                self.tfm_rms_eps,
            )?;
            ops::cast_x_to_f16_scratch(rt, &ws.tfm_norm, t * hid)?;
            ops::linear_q8_soa_from_f16_x(rt, &blk.attn_q, None, &mut ws.tfm_q, t)?;
            ops::linear_q8_soa_from_f16_x(rt, &blk.attn_k, None, &mut ws.tfm_k, t)?;
            ops::linear_q8_soa_from_f16_x(rt, &blk.attn_v, None, &mut ws.tfm_v, t)?;
            ops::rope_neox_kv_ring_write_f16(
                rt,
                &mut ws.tfm_q,
                &ws.tfm_k,
                &ws.tfm_v,
                &mut state.tfm_k_ring[l],
                &mut state.tfm_v_ring[l],
                t,
                self.tfm_n_head,
                state.tfm_pos,
                state.tfm_ring_mask,
                self.tfm_rope_theta,
            )?;
            ops::causal_sliding_attention_f16_ring(
                rt,
                &ws.tfm_q,
                &state.tfm_k_ring[l],
                &state.tfm_v_ring[l],
                &mut ws.tfm_attn,
                state.tfm_pos,
                t,
                self.tfm_n_head,
                self.tfm_window,
                state.tfm_ring_mask,
                scale,
            )?;
            ops::linear_q8_soa_wmma(rt, &blk.attn_output, &ws.tfm_attn, None, &mut ws.tfm_proj, t)?;
            ops::add_scaled_residual_f32(
                rt,
                &ws.tfm_x,
                &ws.tfm_proj,
                &blk.attn_scale,
                &mut ws.tfm_res,
                t,
                hid,
            )?;
            std::mem::swap(&mut ws.tfm_x, &mut ws.tfm_res);

            ops::rms_norm_f32(
                rt,
                &ws.tfm_x,
                &blk.ffn_norm,
                &mut ws.tfm_norm,
                t,
                hid,
                self.tfm_rms_eps,
            )?;
            ops::cast_x_to_f16_scratch(rt, &ws.tfm_norm, t * hid)?;
            ops::linear_q8_soa_from_f16_x(rt, &blk.ffn_gate, None, &mut ws.tfm_gate, t)?;
            ops::linear_q8_soa_from_f16_x(rt, &blk.ffn_up, None, &mut ws.tfm_up, t)?;
            ops::swiglu_f32(rt, &ws.tfm_gate, &ws.tfm_up, &mut ws.tfm_mid, t * inter)?;
            ops::linear_q8_soa_wmma(rt, &blk.ffn_down, &ws.tfm_mid, None, &mut ws.tfm_proj, t)?;
            ops::add_scaled_residual_f32(
                rt,
                &ws.tfm_x,
                &ws.tfm_proj,
                &blk.ffn_scale,
                &mut ws.tfm_res,
                t,
                hid,
            )?;
            std::mem::swap(&mut ws.tfm_x, &mut ws.tfm_res);
        }
        state.tfm_pos += t;

        if !run_upsample_dac {
            return Ok(Vec::new());
        }

        ops::rms_norm_f32(
            rt,
            &ws.tfm_x,
            &self.tfm_norm,
            &mut ws.tfm_norm,
            t,
            hid,
            self.tfm_rms_eps,
        )?;
        ops::linear_q8_soa_wmma(
            rt,
            &self.tfm_output_proj_w,
            &ws.tfm_norm,
            Some(&self.tfm_output_proj_b),
            &mut ws.buf_b,
            t,
        )?;
        ops::transpose_2d_f32(rt, &ws.buf_b, &mut ws.buf_a, t, latent)?;
        let mut cur_t = t;

        // Stage D: 2x (CausalTransConv k=2,s=2 + stateful ConvNeXt with fused transpose_add_scaled)
        for (i, upb) in self.upsample.iter().enumerate() {
            let next_t = cur_t * 2;
            ops::transconv1d_causal_f16(
                rt,
                &ws.buf_a,
                &upb.conv_w,
                &upb.conv_b,
                &mut ws.buf_b,
                latent,
                latent,
                cur_t,
                2,
                2,
            )?;
            ops::dwconv1d_causal_k7_stateful_f32(
                rt,
                &mut state.up_dw_hist[i],
                &ws.buf_b,
                &upb.dwconv_w,
                &upb.dwconv_b,
                &mut ws.buf_c,
                latent,
                next_t,
            )?;
            ops::transpose_2d_f32(rt, &ws.buf_c, &mut ws.buf_a, latent, next_t)?;
            ops::layer_norm_f32(
                rt,
                &ws.buf_a,
                &upb.norm_w,
                &upb.norm_b,
                &mut ws.buf_c,
                next_t,
                latent,
                1e-6,
            )?;
            ops::linear_q8_soa_wmma(
                rt,
                &upb.pwconv1_w,
                &ws.buf_c,
                Some(&upb.pwconv1_b),
                &mut ws.buf_a,
                next_t,
            )?;
            ops::gelu_tanh_f32(rt, &mut ws.buf_a, next_t * (latent * 4))?;
            ops::linear_q8_soa_wmma(
                rt,
                &upb.pwconv2_w,
                &ws.buf_a,
                Some(&upb.pwconv2_b),
                &mut ws.buf_c,
                next_t,
            )?;
            ops::transpose_add_scaled_ct_f32(
                rt,
                &mut ws.buf_b,
                &ws.buf_c,
                &upb.gamma,
                next_t,
                latent,
            )?;
            std::mem::swap(&mut ws.buf_a, &mut ws.buf_b);
            cur_t = next_t;
        }

        // Stage E: stateful DAC v2 (ping-pong inside ws.buf_{a,b,c}, zero allocs)
        ops::conv1d_causal_stateful_f16(
            rt,
            &mut state.dac_pre_hist,
            6,
            &ws.buf_a,
            &self.dac_pre_w,
            &self.dac_pre_b,
            &mut ws.buf_b,
            1024,
            1536,
            cur_t,
            7,
            1,
        )?;
        std::mem::swap(&mut ws.buf_a, &mut ws.buf_b);

        for (bi, blk) in self.dac_blocks.iter().enumerate() {
            ops::snake_beta_f32(
                rt,
                &ws.buf_a,
                &blk.snake1.a,
                &blk.snake1.inv_b,
                &mut ws.buf_b,
                blk.in_ch,
                cur_t,
            )?;
            let next_t = cur_t * blk.stride;
            ops::transconv1d_causal_stateful_f16(
                rt,
                &mut state.dac_tc_prev[bi],
                state.dac_has_prev,
                &ws.buf_b,
                &blk.tcw,
                &blk.tcb,
                &mut ws.buf_a,
                blk.in_ch,
                blk.out_ch,
                cur_t,
                blk.kernel,
                blk.stride,
            )?;

            let c = blk.out_ch;
            for (ri, ru) in blk.res.iter().enumerate() {
                let hist_len = 6 * ru.dilation;
                ops::snake_beta_f32(rt, &ws.buf_a, &ru.act1.a, &ru.act1.inv_b, &mut ws.buf_b, c, next_t)?;
                ops::conv1d_causal_stateful_f16(
                    rt,
                    &mut state.dac_res_hist[bi][ri],
                    hist_len,
                    &ws.buf_b,
                    &ru.c1w,
                    &ru.c1b,
                    &mut ws.buf_c,
                    c,
                    c,
                    next_t,
                    7,
                    ru.dilation,
                )?;
                ops::snake_beta_f32(rt, &ws.buf_c, &ru.act2.a, &ru.act2.inv_b, &mut ws.buf_b, c, next_t)?;
                ops::conv1d_causal_f16(
                    rt,
                    &ws.buf_b,
                    &ru.c2w,
                    &ru.c2b,
                    &mut ws.buf_c,
                    c,
                    c,
                    next_t,
                    1,
                    1,
                )?;
                ops::add_f32(rt, &ws.buf_a, &ws.buf_c, &mut ws.buf_b, c * next_t)?;
                std::mem::swap(&mut ws.buf_a, &mut ws.buf_b);
            }
            cur_t = next_t;
        }

        state.dac_has_prev = true;

        // Always update dac_post_hist so future streaming chunks stay bit-exact!
        ops::snake_beta_f32(
            rt,
            &ws.buf_a,
            &self.dac_snake_post.a,
            &self.dac_snake_post.inv_b,
            &mut ws.buf_b,
            96,
            cur_t,
        )?;

        if !emit_audio {
            ops::update_conv_hist_f32(rt, &mut state.dac_post_hist, &ws.buf_b, 96, 6, cur_t)?;
            return Ok(Vec::new());
        }

        ops::conv1d_oc1_k7_hist_clamp_f32(
            rt,
            Some(&state.dac_post_hist),
            &ws.buf_b,
            &self.dac_post_w,
            Some(&self.dac_post_b),
            &mut ws.buf_a,
            96,
            6,
            cur_t,
            -1.0,
            1.0,
        )?;
        ops::update_conv_hist_f32(rt, &mut state.dac_post_hist, &ws.buf_b, 96, 6, cur_t)?;

        Ok(rt.stream.clone_dtoh(&ws.buf_a.slice(0..cur_t))?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det_q8(rt: &CudaRuntime, nrows: usize, ncols: usize, seed: u32) -> Q8SoaMatrix {
        let nb = ncols / 32;
        let mut qs = vec![0i8; nrows * ncols];
        let mut ds = vec![f16::ZERO; nrows * nb];
        let mut s = seed.wrapping_add(1);
        let mut next = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            s
        };
        for r in 0..nrows {
            for b in 0..nb {
                let d = 0.002 + ((next() & 0xff) as f32) * 0.00002;
                ds[r * nb + b] = f16::from_f32(d);
                for i in 0..32 {
                    qs[r * ncols + b * 32 + i] = ((next() % 17) as i32 - 8) as i8;
                }
            }
        }
        Q8SoaMatrix {
            qs: rt.stream.clone_htod(&qs).unwrap(),
            ds: rt.stream.clone_htod(&ds).unwrap(),
            nrows,
            ncols,
        }
    }

    fn det_f16(rt: &CudaRuntime, n: usize, scale: f32, seed: u32) -> CudaSlice<f16> {
        let mut s = seed.wrapping_add(1);
        let data: Vec<f16> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                let v = (((s >> 16) & 0x3ff) as f32 / 1024.0 - 0.5) * scale;
                f16::from_f32(v)
            })
            .collect();
        rt.upload_f16(&data).unwrap()
    }

    fn det_f32(rt: &CudaRuntime, n: usize, scale: f32, bias: f32, seed: u32) -> CudaSlice<f32> {
        let mut s = seed.wrapping_add(1);
        let data: Vec<f32> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                let v = (((s >> 16) & 0x3ff) as f32 / 1024.0 - 0.5) * scale + bias;
                v
            })
            .collect();
        rt.upload_f32(&data).unwrap()
    }

    fn make_synthetic_codec_decoder(rt: &CudaRuntime) -> CodecDecoder {
        let num_quantizers = 16usize;
        let num_semantic = 1usize;
        let num_acoustic = 15usize;
        let codebook_dim = 256usize;
        let vq_hidden = 512usize;
        let cb_size = 64usize; // small codebook for fast unit test
        let latent = 1024usize;
        let tfm_hidden = 512usize;
        let tfm_layers = 2usize; // 2L for fast unit test (real is 8L)
        let tfm_n_head = 8usize;
        let tfm_head_dim = 64usize;
        let tfm_inter = 1024usize;
        let tfm_window = 72usize;

        let make_snake = |c: usize, seed: u32| SnakeBetaParams {
            a: det_f32(rt, c, 0.5, 1.0, seed),
            inv_b: det_f32(rt, c, 0.5, 1.0, seed + 1),
        };
        let make_tfm = |l: usize| {
            let sd = (l as u32 + 1) * 100;
            PreTfmLayer {
                attn_norm: det_f32(rt, tfm_hidden, 0.1, 1.0, sd + 1),
                attn_q: det_q8(rt, tfm_n_head * tfm_head_dim, tfm_hidden, sd + 2),
                attn_k: det_q8(rt, tfm_n_head * tfm_head_dim, tfm_hidden, sd + 3),
                attn_v: det_q8(rt, tfm_n_head * tfm_head_dim, tfm_hidden, sd + 4),
                attn_output: det_q8(rt, tfm_hidden, tfm_n_head * tfm_head_dim, sd + 5),
                attn_scale: det_f32(rt, tfm_hidden, 0.1, 0.1, sd + 6),
                ffn_norm: det_f32(rt, tfm_hidden, 0.1, 1.0, sd + 7),
                ffn_gate: det_q8(rt, tfm_inter, tfm_hidden, sd + 8),
                ffn_up: det_q8(rt, tfm_inter, tfm_hidden, sd + 9),
                ffn_down: det_q8(rt, tfm_hidden, tfm_inter, sd + 10),
                ffn_scale: det_f32(rt, tfm_hidden, 0.1, 0.1, sd + 11),
            }
        };
        let make_up = |i: usize| {
            let sd = (i as u32 + 1) * 1000;
            UpsampleBlock {
                conv_w: det_f16(rt, latent * latent * 2, 0.05, sd + 1),
                conv_b: det_f32(rt, latent, 0.02, 0.0, sd + 2),
                dwconv_w: det_f16(rt, latent * 7, 0.1, sd + 3),
                dwconv_b: det_f32(rt, latent, 0.02, 0.0, sd + 4),
                norm_w: det_f32(rt, latent, 0.1, 1.0, sd + 5),
                norm_b: det_f32(rt, latent, 0.02, 0.0, sd + 6),
                pwconv1_w: det_q8(rt, latent * 4, latent, sd + 7),
                pwconv1_b: det_f32(rt, latent * 4, 0.02, 0.0, sd + 8),
                pwconv2_w: det_q8(rt, latent, latent * 4, sd + 9),
                pwconv2_b: det_f32(rt, latent, 0.02, 0.0, sd + 10),
                gamma: det_f32(rt, latent, 0.1, 0.1, sd + 11),
            }
        };
        let strides = [8usize, 5, 4, 3];
        let chs = [1536usize, 768, 384, 192, 96];
        let dils = [1usize, 3, 9];
        let make_dac = |i: usize| {
            let in_ch = chs[i];
            let out_ch = chs[i + 1];
            let stride = strides[i];
            let kernel = 2 * stride;
            let sd = (i as u32 + 1) * 5000;
            let make_res = |r: usize| DacResUnit {
                act1: make_snake(out_ch, sd + r as u32 * 20),
                c1w: det_f16(rt, out_ch * out_ch * 7, 0.01, sd + r as u32 * 20 + 2),
                c1b: det_f32(rt, out_ch, 0.01, 0.0, sd + r as u32 * 20 + 3),
                act2: make_snake(out_ch, sd + r as u32 * 20 + 4),
                c2w: det_f16(rt, out_ch * out_ch, 0.01, sd + r as u32 * 20 + 6),
                c2b: det_f32(rt, out_ch, 0.01, 0.0, sd + r as u32 * 20 + 7),
                dilation: dils[r],
            };
            DacBlock {
                snake1: make_snake(in_ch, sd),
                tcw: det_f16(rt, in_ch * out_ch * kernel, 0.01, sd + 2),
                tcb: det_f32(rt, out_ch, 0.01, 0.0, sd + 3),
                res: [make_res(0), make_res(1), make_res(2)],
                in_ch,
                out_ch,
                stride,
                kernel,
            }
        };

        let stream_state =
            CodecStreamState::new(rt, tfm_layers, tfm_window, tfm_n_head * tfm_head_dim, latent)
                .unwrap();
        let ws = CodecWorkspace::new(rt, num_quantizers, codebook_dim).unwrap();
        CodecDecoder {
            num_quantizers,
            num_semantic,
            num_acoustic,
            codebook_dim,
            vq_hidden,
            cb_size,
            sem_codebooks_f16: det_f16(rt, num_semantic * cb_size * codebook_dim, 0.2, 11),
            aco_codebooks_f16: det_f16(rt, num_acoustic * cb_size * codebook_dim, 0.2, 12),
            sem_out_proj_w: det_f16(rt, vq_hidden * codebook_dim, 0.05, 13),
            aco_out_proj_w: det_f16(rt, vq_hidden * codebook_dim, 0.05, 14),
            pre_conv_w: det_f16(rt, latent * vq_hidden * 3, 0.02, 15),
            pre_conv_b: det_f32(rt, latent, 0.01, 0.0, 16),
            tfm_hidden,
            tfm_latent: latent,
            tfm_layers,
            tfm_n_head,
            tfm_head_dim,
            tfm_inter,
            tfm_window,
            tfm_rope_theta: 10000.0,
            tfm_rms_eps: 1e-5,
            tfm_input_proj_w: det_q8(rt, tfm_hidden, latent, 17),
            tfm_input_proj_b: det_f32(rt, tfm_hidden, 0.01, 0.0, 18),
            tfm_blocks: (0..tfm_layers).map(make_tfm).collect(),
            tfm_norm: det_f32(rt, tfm_hidden, 0.1, 1.0, 19),
            tfm_output_proj_w: det_q8(rt, latent, tfm_hidden, 20),
            tfm_output_proj_b: det_f32(rt, latent, 0.01, 0.0, 21),
            upsample: [make_up(0), make_up(1)],
            dac_pre_w: det_f16(rt, 1536 * 1024 * 7, 0.01, 22),
            dac_pre_b: det_f32(rt, 1536, 0.01, 0.0, 23),
            dac_blocks: [make_dac(0), make_dac(1), make_dac(2), make_dac(3)],
            dac_snake_post: make_snake(96, 24),
            dac_post_w: det_f16(rt, 96 * 7, 0.05, 26),
            dac_post_b: det_f32(rt, 1, 0.01, 0.0, 27),
            stream_state: Some(stream_state),
            ref_state_cache: None,
            ref_cache_hash: None,
            ws: Some(ws),
        }
    }

    fn try_cuda_runtime() -> Option<CudaRuntime> {
        let require_gpu = std::env::var("QWENTTS_REQUIRE_GPU")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        match CudaRuntime::new(0) {
            Ok(rt) => Some(rt),
            Err(e) if require_gpu => {
                panic!("CUDA device 0 required (QWENTTS_REQUIRE_GPU=1): {e:#}");
            }
            Err(e) => {
                eprintln!("[skip] CUDA runtime unavailable ({e}); skipping GPU test");
                None
            }
        }
    }

    #[test]
    fn gpu_codec_decoder_tail_prime_and_chunk_parity() {
        let Some(mut rt) = try_cuda_runtime() else {
            return;
        };
        let mut dec = make_synthetic_codec_decoder(&rt);

        let ref_t = 36usize;
        let gen_t = 19usize;
        let mut ref_kt = vec![0i32; 16 * ref_t];
        let mut gen_kt = vec![0i32; 16 * gen_t];
        for k in 0..16 {
            for t in 0..ref_t {
                ref_kt[k * ref_t + t] = ((k * 7 + t * 13) % 64) as i32;
            }
            for t in 0..gen_t {
                gen_kt[k * gen_t + t] = ((k * 11 + t * 5 + 3) % 64) as i32;
            }
        }
        let mut gen_frames = Vec::with_capacity(gen_t);
        for t in 0..gen_t {
            let mut f = [0i32; 16];
            for k in 0..16 {
                f[k] = gen_kt[k * gen_t + t];
            }
            gen_frames.push(f);
        }

        // 1. Verify tail-only priming (12 frames through Stage D/E) == full priming (all 36 frames).
        let mut full_state = CodecStreamState::new(
            &rt,
            dec.tfm_layers,
            dec.tfm_window,
            dec.tfm_n_head * dec.tfm_head_dim,
            dec.tfm_latent,
        )
        .unwrap();
        let mut ws = dec.ws.take().unwrap();
        full_state.reset(&rt).unwrap();
        let mut t0 = 0usize;
        while t0 < ref_t {
            let t_len = (ref_t - t0).min(STREAM_CHUNK_FRAMES);
            let mut sub = vec![0i32; 16 * t_len];
            for k in 0..16 {
                sub[k * t_len..(k + 1) * t_len]
                    .copy_from_slice(&ref_kt[k * ref_t + t0..k * ref_t + t0 + t_len]);
            }
            dec.decode_step_stream(&mut rt, &mut full_state, &mut ws, &sub, t_len, true, false)
                .unwrap();
            t0 += t_len;
        }
        let mut pcm_full_prime = Vec::with_capacity(gen_t * TOKENIZER_HOP_LENGTH);
        t0 = 0;
        while t0 < gen_t {
            let t_len = (gen_t - t0).min(STREAM_CHUNK_FRAMES);
            let mut sub = vec![0i32; 16 * t_len];
            for k in 0..16 {
                sub[k * t_len..(k + 1) * t_len]
                    .copy_from_slice(&gen_kt[k * gen_t + t0..k * gen_t + t0 + t_len]);
            }
            pcm_full_prime.extend_from_slice(
                &dec.decode_step_stream(&mut rt, &mut full_state, &mut ws, &sub, t_len, true, true)
                    .unwrap(),
            );
            t0 += t_len;
        }
        dec.ws = Some(ws);

        let pcm_tail_prime = dec
            .decode_with_icl_ref(&mut rt, Some((&ref_kt, ref_t)), &gen_kt, gen_t)
            .unwrap();
        assert_eq!(pcm_full_prime.len(), pcm_tail_prime.len());
        let mut max_diff_prime = 0.0f32;
        for (a, b) in pcm_full_prime.iter().zip(pcm_tail_prime.iter()) {
            max_diff_prime = max_diff_prime.max((a - b).abs());
        }
        assert!(
            max_diff_prime <= 1e-4,
            "tail-only prime vs full prime max_diff={max_diff_prime}"
        );

        // 2. Verify streaming chunk_frames = 8 and odd chunk_frames = 3 match batch T=16.
        for chunk_frames in [8usize, 3usize] {
            dec.begin_stream(&mut rt, Some((&ref_kt, ref_t))).unwrap();
            let mut pcm_stream = Vec::with_capacity(gen_t * TOKENIZER_HOP_LENGTH);
            for chunk in gen_frames.chunks(chunk_frames) {
                pcm_stream.extend_from_slice(&dec.decode_stream_frames(&mut rt, chunk).unwrap());
            }
            assert_eq!(pcm_stream.len(), pcm_tail_prime.len());
            let mut max_diff = 0.0f32;
            let mut exact = true;
            for (a, b) in pcm_tail_prime.iter().zip(pcm_stream.iter()) {
                if a.to_bits() != b.to_bits() {
                    exact = false;
                }
                max_diff = max_diff.max((a - b).abs());
            }
            assert!(
                max_diff <= 1e-4,
                "chunk_frames={chunk_frames} vs batch max_diff={max_diff} (exact={exact})"
            );
            eprintln!(
                "[CodecParity] chunk_frames={chunk_frames}: max_diff={max_diff:.6e} exact={exact}"
            );
        }
        eprintln!("[CodecParity] tail-only prime (12) vs full prime ({ref_t}): max_diff={max_diff_prime:.6e}");
    }
}
