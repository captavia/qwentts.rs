use crate::gguf::{GgmlType, GgufFile};
use anyhow::{bail, Context, Result};
use cudarc::driver::{
    sys as cuda_sys, CudaContext, CudaFunction, CudaGraph, CudaSlice, CudaStream, DevicePtr,
    LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use half::f16;
use std::sync::Arc;

pub mod ops;

const PTX_BUNDLE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ptx_bundle.bin"));

fn read_varint(data: &[u8], pos: &mut usize) -> Result<usize> {
    let mut val = 0usize;
    let mut shift = 0u32;
    loop {
        if *pos >= data.len() {
            bail!("truncated varint in embedded PTX bundle");
        }
        let b = data[*pos];
        *pos += 1;
        if shift >= 63 {
            bail!("varint overflow in embedded PTX bundle");
        }
        val |= ((b & 0x7F) as usize) << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
    }
}

fn unpack_ptx_bundle(data: &[u8]) -> Result<[String; 5]> {
    const HEADER_LEN: usize = 4 + 4 + 5 * 4;
    const MIN_MATCH: usize = 5;
    if data.len() < HEADER_LEN || &data[..4] != b"QPTX" {
        bail!("invalid embedded PTX bundle header");
    }
    let total_len = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    let mut lens = [0usize; 5];
    let mut sum_lens = 0usize;
    for (i, len) in lens.iter_mut().enumerate() {
        let off = 8 + i * 4;
        *len = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
        sum_lens = sum_lens
            .checked_add(*len)
            .context("PTX bundle length overflow")?;
    }
    if sum_lens != total_len {
        bail!("corrupt embedded PTX bundle section lengths");
    }

    let mut out = Vec::with_capacity(total_len);
    let mut pos = HEADER_LEN;
    while out.len() < total_len {
        if pos >= data.len() {
            bail!("truncated token in embedded PTX bundle");
        }
        let token = data[pos];
        pos += 1;
        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            lit_len = lit_len
                .checked_add(read_varint(data, &mut pos)?)
                .context("PTX literal length overflow")?;
        }
        if pos + lit_len > data.len() || out.len() + lit_len > total_len {
            bail!("corrupt literal run in embedded PTX bundle");
        }
        out.extend_from_slice(&data[pos..pos + lit_len]);
        pos += lit_len;
        if out.len() == total_len {
            break;
        }
        let offset = read_varint(data, &mut pos)?;
        if offset == 0 || offset > out.len() {
            bail!("corrupt match offset in embedded PTX bundle");
        }
        let mut match_len = (token & 0x0F) as usize + MIN_MATCH;
        if (token & 0x0F) == 15 {
            match_len = match_len
                .checked_add(read_varint(data, &mut pos)?)
                .context("PTX match length overflow")?;
        }
        if out.len() + match_len > total_len {
            bail!("corrupt match length in embedded PTX bundle");
        }
        let start = out.len() - offset;
        if offset >= match_len {
            out.extend_from_within(start..start + match_len);
        } else {
            for _ in 0..match_len {
                let b = out[out.len() - offset];
                out.push(b);
            }
        }
    }
    if pos != data.len() {
        bail!("trailing bytes in embedded PTX bundle");
    }

    let mut cursor = 0usize;
    let mut parts = Vec::with_capacity(5);
    for len in lens {
        let end = cursor + len;
        let s = String::from_utf8(out[cursor..end].to_vec())
            .context("embedded PTX module is not valid UTF-8")?;
        parts.push(s);
        cursor = end;
    }
    parts
        .try_into()
        .map_err(|_| anyhow::anyhow!("unexpected PTX bundle part count"))
}

pub struct Q8SoaMatrix {
    pub qs: CudaSlice<i8>,
    pub ds: CudaSlice<f16>,
    pub nrows: usize,
    pub ncols: usize,
    pub arena_ptrs: Option<(cuda_sys::CUdeviceptr, cuda_sys::CUdeviceptr)>,
    pub l2_cached: bool,
}

impl Q8SoaMatrix {
    pub fn new(qs: CudaSlice<i8>, ds: CudaSlice<f16>, nrows: usize, ncols: usize) -> Self {
        Self {
            qs,
            ds,
            nrows,
            ncols,
            arena_ptrs: None,
            l2_cached: false,
        }
    }

    #[inline]
    pub fn aligned_soa_bytes(nrows: usize, ncols: usize) -> (usize, usize) {
        let qs_bytes = (nrows * ncols + 255) & !255;
        let ds_bytes = (nrows * (ncols / 32) * 2 + 255) & !255;
        (qs_bytes, ds_bytes)
    }

    #[inline]
    pub fn qs_ptr(&self, stream: &CudaStream) -> cuda_sys::CUdeviceptr {
        if let Some((qp, _)) = self.arena_ptrs {
            qp
        } else {
            let (p, _g) = self.qs.device_ptr(stream);
            p
        }
    }

    #[inline]
    pub fn ds_ptr(&self, stream: &CudaStream) -> cuda_sys::CUdeviceptr {
        if let Some((_, dp)) = self.arena_ptrs {
            dp
        } else {
            let (p, _g) = self.ds.device_ptr(stream);
            p
        }
    }
}

pub enum LinearWeight {
    Q8Soa(Q8SoaMatrix),
    F16 {
        data: CudaSlice<f16>,
        nrows: usize,
        ncols: usize,
    },
}

impl LinearWeight {
    pub fn nrows(&self) -> usize {
        match self {
            Self::Q8Soa(m) => m.nrows,
            Self::F16 { nrows, .. } => *nrows,
        }
    }

    pub fn ncols(&self) -> usize {
        match self {
            Self::Q8Soa(m) => m.ncols,
            Self::F16 { ncols, .. } => *ncols,
        }
    }
}

pub struct CudaKernels {
    pub q8_0_repack_to_soa: CudaFunction,
    pub quantize_row_q8_soa: CudaFunction,
    pub rms_norm_quantize_q8_soa_f32: CudaFunction,
    pub gemv_q8_0_soa_n1: CudaFunction,
    pub gemv_q8_0_soa_n1_l2: CudaFunction,
    pub gemv_q8_0_soa_n1_r1: CudaFunction,
    pub gemv_q8_0_soa_n1_r1_l2: CudaFunction,
    pub gemv_q8_0_soa_n1_add: CudaFunction,
    pub gemv_q8_0_soa_n1_add_l2: CudaFunction,
    pub gemv_q8_0_soa_n1_add_r1: CudaFunction,
    pub gemv_q8_0_soa_n1_add_r1_l2: CudaFunction,
    pub gemv_q8_0_soa_qkv_n1: CudaFunction,
    pub gemv_q8_0_soa_qkv_n1_l2: CudaFunction,
    pub gemv_q8_0_soa_qkv_n1_r1: CudaFunction,
    pub gemv_q8_0_soa_qkv_n1_r1_l2: CudaFunction,
    pub gemv_q8_0_soa_glu_q8_soa_n1: CudaFunction,
    pub gemv_q8_0_soa_glu_q8_soa_n1_l2: CudaFunction,
    pub gemv_q8_0_soa_glu_f32_n1: CudaFunction,
    pub gemv_q8_0_soa_glu_f32_n1_l2: CudaFunction,
    pub gemv_q8_0_soa_n2: CudaFunction,
    pub gemv_q8_0_soa_n2_l2: CudaFunction,
    pub gemv_q8_0_soa_n2_add: CudaFunction,
    pub gemv_q8_0_soa_n2_add_l2: CudaFunction,
    pub gemv_q8_0_soa_qkv_n2: CudaFunction,
    pub gemv_q8_0_soa_qkv_n2_l2: CudaFunction,
    pub gemv_q8_0_soa_glu_q8_soa_n2: CudaFunction,
    pub gemv_q8_0_soa_glu_q8_soa_n2_l2: CudaFunction,
    pub gemv_q8_0_soa_glu_f32_n2: CudaFunction,
    pub gemv_q8_0_soa_glu_f32_n2_l2: CudaFunction,
    pub dequant_q8_0_soa_to_f16: CudaFunction,
    pub f32_to_f16: CudaFunction,
    pub f16_to_f32: CudaFunction,

    pub rms_norm_f32: CudaFunction,
    pub qk_norm_rope_neox_f32: CudaFunction,
    pub qk_norm_rope_kv_write_decode_f16: CudaFunction,
    pub qk_norm_rope_table_kv_write_decode_f16: CudaFunction,
    pub kv_cache_write_f16: CudaFunction,
    pub kv_cache_realloc_copy_f16: CudaFunction,
    pub gqa_attention_decode_f16kv_ptr: CudaFunction,
    pub gqa_attention_decode_splitk_f16kv_ptr: CudaFunction,
    pub gqa_attention_decode_splitk_reduce: CudaFunction,
    pub gqa_attention_decode_splitk_reduce_q8_soa: CudaFunction,
    pub cp_qk_rope_attn_q8_soa_f16kv: CudaFunction,
    pub gqa_attention_prefill_f16kv: CudaFunction,
    pub q_to_gqa_grouped_f16: CudaFunction,
    pub causal_softmax_f32_to_f16: CudaFunction,
    pub gqa_grouped_to_attn_f32: CudaFunction,
    pub causal_sliding_attention_f32: CudaFunction,
    pub causal_sliding_attention_f32_hist: CudaFunction,
    pub rope_neox_kv_ring_write_f16: CudaFunction,
    pub causal_sliding_attention_f16_ring: CudaFunction,
    pub swiglu_f32: CudaFunction,
    pub silu_inplace_f32: CudaFunction,
    pub add_f32: CudaFunction,
    pub add_scaled_residual_f32: CudaFunction,
    pub add_bias_f32: CudaFunction,
    pub add_bias_ch_first_f32: CudaFunction,
    pub embed_gather_q8_0_soa: CudaFunction,
    pub embed_gather_q8_0_soa_indirect: CudaFunction,
    pub compose_talker_embed_16: CudaFunction,
    pub compose_talker_embed_16_indexed: CudaFunction,
    pub advance_decode_counters: CudaFunction,
    pub fill_philox_uniforms_16: CudaFunction,
    pub sample_talker_c0_f32: CudaFunction,
    pub sum_ref_codes_batch: CudaFunction,
    pub transpose_2d_f32: CudaFunction,
    pub transpose_add_scaled_ct_f32: CudaFunction,
    pub sample_top_kp_f32_v2048: CudaFunction,

    pub im2col_1d_causal_f16: CudaFunction,
    pub im2col_1d_causal_hist_f16: CudaFunction,
    pub update_conv_hist_f32: CudaFunction,
    pub concat_prev1_ct_f32_to_f16: CudaFunction,
    pub concat_prev1_ct_f32_to_f16_padded: CudaFunction,
    pub copy_ct_f32_to_f16_padded: CudaFunction,
    pub scatter_ct_tile_bias_f32: CudaFunction,
    pub slice_ct_f32_to_f16: CudaFunction,
    pub col2im_transconv1d_causal_f32: CudaFunction,
    pub snake_beta_f32: CudaFunction,
    pub dwconv1d_causal_k7_f32: CudaFunction,
    pub dwconv1d_causal_k7_hist_f32: CudaFunction,
    pub layer_norm_f32: CudaFunction,
    pub gelu_tanh_f32: CudaFunction,
    pub gelu_erf_f32: CudaFunction,
    pub relu_inplace_f32: CudaFunction,
    pub elu_inplace_f32: CudaFunction,
    pub im2col_1d_reflect_f16: CudaFunction,
    pub im2col_1d_causal_stride_f16: CudaFunction,
    pub clamp_f32: CudaFunction,
    pub rvq_gather_sum_f16: CudaFunction,
    pub conv1d_oc1_k7_hist_clamp_f32: CudaFunction,

    pub gemm_f16_f32_128x128_tn: CudaFunction,
    pub gemm_f16_f32_128x128_nn: CudaFunction,
    pub gemm_f16_f32_128x128_nt: CudaFunction,
    pub gemm_f16_f32_128x64_tn: CudaFunction,
    pub gemm_f16_f32_128x64_nn: CudaFunction,
    pub gemm_f16_f32_128x64_nt: CudaFunction,
    pub gemm_f16_f32_128x32_tn: CudaFunction,
    pub gemm_f16_f32_128x32_nn: CudaFunction,
    pub gemm_f16_f32_128x32_nt: CudaFunction,
    pub gemm_q8_f16_f32_128x128_tn: CudaFunction,
    pub gemm_q8_f16_f32_128x64_tn: CudaFunction,
    pub gemm_q8_f16_f32_128x32_tn: CudaFunction,
    pub conv1d_causal_implicit_f16_f32_128x128: CudaFunction,
    pub conv1d_causal_implicit_f16_f32_128x64: CudaFunction,
    pub conv1d_causal_implicit_f16_f32_128x32: CudaFunction,
}

pub struct CudaRuntime {
    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    pub kernels: CudaKernels,

    // Hardware topology queried once at startup.
    pub sm_count: usize,
    pub l2_cache_bytes: usize,
    pub max_persisting_l2_bytes: usize,
    pub max_access_policy_window_bytes: usize,

    // Reusable scratchpads (grown on demand, uninitialized).
    pub w_f16_scratch: CudaSlice<f16>,
    pub x_f16_scratch: CudaSlice<f16>,
    pub q8_1_qs: CudaSlice<i8>,
    pub q8_1_ds: CudaSlice<f16>,
    pub q8_1_qs_b: CudaSlice<i8>,
    pub q8_1_ds_b: CudaSlice<f16>,
    pub glu_f32_scratch: CudaSlice<f32>,
    pub codec_col_f16: CudaSlice<f16>,
    pub codec_tile_f32: CudaSlice<f32>,
    pub codec_gemm_f32: CudaSlice<f32>,
    pub attn_splitk_o: CudaSlice<f32>,
    pub attn_splitk_m: CudaSlice<f32>,
    pub attn_splitk_l: CudaSlice<f32>,
    pub zero_bias_null: CudaSlice<f32>,
}

impl CudaRuntime {
    pub fn new(device_id: usize) -> Result<Self> {
        if !unsafe { cudarc::driver::sys::is_culib_present() } {
            bail!("CUDA driver library (libcuda.so / nvcuda.dll) not found");
        }
        let ctx = CudaContext::new(device_id)
            .with_context(|| format!("failed to initialize CUDA device {device_id}"))?;
        // Single-stream sequential execution: disable per-slice event tracking
        // to eliminate cuEventRecord/cuStreamWaitEvent overhead and allow CUDA Graph capture.
        unsafe { ctx.disable_event_tracking(); }
        // Non-blocking dedicated stream (required for CUDA Graph stream capture).
        let stream = ctx.new_stream()
            .context("failed to create non-blocking CUDA stream")?;

        let (cc_major, cc_minor) = ctx
            .compute_capability()
            .context("failed to query CUDA compute capability")?;
        if cc_major < 7 || (cc_major == 7 && cc_minor < 5) {
            bail!(
                "unsupported CUDA compute capability sm_{cc_major}{cc_minor} (requires >= sm_75)"
            );
        }
        let force_sm75 = std::env::var("QWENTTS_FORCE_SM75")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let [ptx_q8, ptx_tr, ptx_co, ptx_ge_sm75, ptx_ge_sm80] = unpack_ptx_bundle(PTX_BUNDLE)?;
        let gemm_ptx = if cc_major >= 8 && !force_sm75 {
            ptx_ge_sm80
        } else {
            ptx_ge_sm75
        };

        let sm_count = ctx
            .attribute(cuda_sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .unwrap_or(1)
            .max(1) as usize;
        let l2_cache_bytes = ctx
            .attribute(cuda_sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)
            .unwrap_or(0)
            .max(0) as usize;
        let max_persisting_l2_bytes = ctx
            .attribute(
                cuda_sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
            )
            .unwrap_or(0)
            .max(0) as usize;
        let max_access_policy_window_bytes = ctx
            .attribute(
                cuda_sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE,
            )
            .unwrap_or(0)
            .max(0) as usize;

        let m_q8 = ctx.load_module(Ptx::from_src(ptx_q8))
            .context("failed to load q8_gemv.ptx")?;
        let m_tr = ctx.load_module(Ptx::from_src(ptx_tr))
            .context("failed to load transformer_ops.ptx")?;
        let m_co = ctx.load_module(Ptx::from_src(ptx_co))
            .context("failed to load codec_ops.ptx")?;
        let m_ge = ctx.load_module(Ptx::from_src(gemm_ptx))
            .context("failed to load gemm_f16.ptx")?;

        let kernels = CudaKernels {
            q8_0_repack_to_soa: m_q8.load_function("q8_0_repack_to_soa")?,
            quantize_row_q8_soa: m_q8.load_function("quantize_row_q8_soa")?,
            rms_norm_quantize_q8_soa_f32: m_q8.load_function("rms_norm_quantize_q8_soa_f32")?,
            gemv_q8_0_soa_n1: m_q8.load_function("gemv_q8_0_soa_n1")?,
            gemv_q8_0_soa_n1_l2: m_q8.load_function("gemv_q8_0_soa_n1_l2")?,
            gemv_q8_0_soa_n1_r1: m_q8.load_function("gemv_q8_0_soa_n1_r1")?,
            gemv_q8_0_soa_n1_r1_l2: m_q8.load_function("gemv_q8_0_soa_n1_r1_l2")?,
            gemv_q8_0_soa_n1_add: m_q8.load_function("gemv_q8_0_soa_n1_add")?,
            gemv_q8_0_soa_n1_add_l2: m_q8.load_function("gemv_q8_0_soa_n1_add_l2")?,
            gemv_q8_0_soa_n1_add_r1: m_q8.load_function("gemv_q8_0_soa_n1_add_r1")?,
            gemv_q8_0_soa_n1_add_r1_l2: m_q8.load_function("gemv_q8_0_soa_n1_add_r1_l2")?,
            gemv_q8_0_soa_qkv_n1: m_q8.load_function("gemv_q8_0_soa_qkv_n1")?,
            gemv_q8_0_soa_qkv_n1_l2: m_q8.load_function("gemv_q8_0_soa_qkv_n1_l2")?,
            gemv_q8_0_soa_qkv_n1_r1: m_q8.load_function("gemv_q8_0_soa_qkv_n1_r1")?,
            gemv_q8_0_soa_qkv_n1_r1_l2: m_q8.load_function("gemv_q8_0_soa_qkv_n1_r1_l2")?,
            gemv_q8_0_soa_glu_q8_soa_n1: m_q8.load_function("gemv_q8_0_soa_glu_q8_soa_n1")?,
            gemv_q8_0_soa_glu_q8_soa_n1_l2: m_q8.load_function("gemv_q8_0_soa_glu_q8_soa_n1_l2")?,
            gemv_q8_0_soa_glu_f32_n1: m_q8.load_function("gemv_q8_0_soa_glu_f32_n1")?,
            gemv_q8_0_soa_glu_f32_n1_l2: m_q8.load_function("gemv_q8_0_soa_glu_f32_n1_l2")?,
            gemv_q8_0_soa_n2: m_q8.load_function("gemv_q8_0_soa_n2")?,
            gemv_q8_0_soa_n2_l2: m_q8.load_function("gemv_q8_0_soa_n2_l2")?,
            gemv_q8_0_soa_n2_add: m_q8.load_function("gemv_q8_0_soa_n2_add")?,
            gemv_q8_0_soa_n2_add_l2: m_q8.load_function("gemv_q8_0_soa_n2_add_l2")?,
            gemv_q8_0_soa_qkv_n2: m_q8.load_function("gemv_q8_0_soa_qkv_n2")?,
            gemv_q8_0_soa_qkv_n2_l2: m_q8.load_function("gemv_q8_0_soa_qkv_n2_l2")?,
            gemv_q8_0_soa_glu_q8_soa_n2: m_q8.load_function("gemv_q8_0_soa_glu_q8_soa_n2")?,
            gemv_q8_0_soa_glu_q8_soa_n2_l2: m_q8.load_function("gemv_q8_0_soa_glu_q8_soa_n2_l2")?,
            gemv_q8_0_soa_glu_f32_n2: m_q8.load_function("gemv_q8_0_soa_glu_f32_n2")?,
            gemv_q8_0_soa_glu_f32_n2_l2: m_q8.load_function("gemv_q8_0_soa_glu_f32_n2_l2")?,
            dequant_q8_0_soa_to_f16: m_q8.load_function("dequant_q8_0_soa_to_f16")?,
            f32_to_f16: m_q8.load_function("f32_to_f16")?,
            f16_to_f32: m_q8.load_function("f16_to_f32")?,

            rms_norm_f32: m_tr.load_function("rms_norm_f32")?,
            qk_norm_rope_neox_f32: m_tr.load_function("qk_norm_rope_neox_f32")?,
            qk_norm_rope_kv_write_decode_f16: m_tr.load_function("qk_norm_rope_kv_write_decode_f16")?,
            qk_norm_rope_table_kv_write_decode_f16: m_tr.load_function("qk_norm_rope_table_kv_write_decode_f16")?,
            kv_cache_write_f16: m_tr.load_function("kv_cache_write_f16")?,
            kv_cache_realloc_copy_f16: m_tr.load_function("kv_cache_realloc_copy_f16")?,
            gqa_attention_decode_f16kv_ptr: m_tr.load_function("gqa_attention_decode_f16kv_ptr")?,
            gqa_attention_decode_splitk_f16kv_ptr: m_tr.load_function("gqa_attention_decode_splitk_f16kv_ptr")?,
            gqa_attention_decode_splitk_reduce: m_tr.load_function("gqa_attention_decode_splitk_reduce")?,
            gqa_attention_decode_splitk_reduce_q8_soa: m_tr.load_function("gqa_attention_decode_splitk_reduce_q8_soa")?,
            cp_qk_rope_attn_q8_soa_f16kv: m_tr.load_function("cp_qk_rope_attn_q8_soa_f16kv")?,
            gqa_attention_prefill_f16kv: m_tr.load_function("gqa_attention_prefill_f16kv")?,
            q_to_gqa_grouped_f16: m_tr.load_function("q_to_gqa_grouped_f16")?,
            causal_softmax_f32_to_f16: m_tr.load_function("causal_softmax_f32_to_f16")?,
            gqa_grouped_to_attn_f32: m_tr.load_function("gqa_grouped_to_attn_f32")?,
            causal_sliding_attention_f32: m_tr.load_function("causal_sliding_attention_f32")?,
            causal_sliding_attention_f32_hist: m_tr.load_function("causal_sliding_attention_f32_hist")?,
            rope_neox_kv_ring_write_f16: m_tr.load_function("rope_neox_kv_ring_write_f16")?,
            causal_sliding_attention_f16_ring: m_tr.load_function("causal_sliding_attention_f16_ring")?,
            swiglu_f32: m_tr.load_function("swiglu_f32")?,
            silu_inplace_f32: m_tr.load_function("silu_inplace_f32")?,
            add_f32: m_tr.load_function("add_f32")?,
            add_scaled_residual_f32: m_tr.load_function("add_scaled_residual_f32")?,
            add_bias_f32: m_tr.load_function("add_bias_f32")?,
            add_bias_ch_first_f32: m_tr.load_function("add_bias_ch_first_f32")?,
            embed_gather_q8_0_soa: m_tr.load_function("embed_gather_q8_0_soa")?,
            embed_gather_q8_0_soa_indirect: m_tr.load_function("embed_gather_q8_0_soa_indirect")?,
            compose_talker_embed_16: m_tr.load_function("compose_talker_embed_16")?,
            compose_talker_embed_16_indexed: m_tr.load_function("compose_talker_embed_16_indexed")?,
            advance_decode_counters: m_tr.load_function("advance_decode_counters")?,
            fill_philox_uniforms_16: m_tr.load_function("fill_philox_uniforms_16")?,
            sample_talker_c0_f32: m_tr.load_function("sample_talker_c0_f32")?,
            sum_ref_codes_batch: m_tr.load_function("sum_ref_codes_batch")?,
            transpose_2d_f32: m_tr.load_function("transpose_2d_f32")?,
            transpose_add_scaled_ct_f32: m_tr.load_function("transpose_add_scaled_ct_f32")?,
            sample_top_kp_f32_v2048: m_tr.load_function("sample_top_kp_f32_v2048")?,

            im2col_1d_causal_f16: m_co.load_function("im2col_1d_causal_f16")?,
            im2col_1d_causal_hist_f16: m_co.load_function("im2col_1d_causal_hist_f16")?,
            update_conv_hist_f32: m_co.load_function("update_conv_hist_f32")?,
            concat_prev1_ct_f32_to_f16: m_co.load_function("concat_prev1_ct_f32_to_f16")?,
            concat_prev1_ct_f32_to_f16_padded: m_co.load_function("concat_prev1_ct_f32_to_f16_padded")?,
            copy_ct_f32_to_f16_padded: m_co.load_function("copy_ct_f32_to_f16_padded")?,
            scatter_ct_tile_bias_f32: m_co.load_function("scatter_ct_tile_bias_f32")?,
            slice_ct_f32_to_f16: m_co.load_function("slice_ct_f32_to_f16")?,
            col2im_transconv1d_causal_f32: m_co.load_function("col2im_transconv1d_causal_f32")?,
            snake_beta_f32: m_co.load_function("snake_beta_f32")?,
            dwconv1d_causal_k7_f32: m_co.load_function("dwconv1d_causal_k7_f32")?,
            dwconv1d_causal_k7_hist_f32: m_co.load_function("dwconv1d_causal_k7_hist_f32")?,
            layer_norm_f32: m_co.load_function("layer_norm_f32")?,
            gelu_tanh_f32: m_co.load_function("gelu_tanh_f32")?,
            gelu_erf_f32: m_co.load_function("gelu_erf_f32")?,
            relu_inplace_f32: m_co.load_function("relu_inplace_f32")?,
            elu_inplace_f32: m_co.load_function("elu_inplace_f32")?,
            im2col_1d_reflect_f16: m_co.load_function("im2col_1d_reflect_f16")?,
            im2col_1d_causal_stride_f16: m_co.load_function("im2col_1d_causal_stride_f16")?,
            clamp_f32: m_co.load_function("clamp_f32")?,
            rvq_gather_sum_f16: m_co.load_function("rvq_gather_sum_f16")?,
            conv1d_oc1_k7_hist_clamp_f32: m_co.load_function("conv1d_oc1_k7_hist_clamp_f32")?,

            gemm_f16_f32_128x128_tn: m_ge.load_function("gemm_f16_f32_128x128_tn")?,
            gemm_f16_f32_128x128_nn: m_ge.load_function("gemm_f16_f32_128x128_nn")?,
            gemm_f16_f32_128x128_nt: m_ge.load_function("gemm_f16_f32_128x128_nt")?,
            gemm_f16_f32_128x64_tn: m_ge.load_function("gemm_f16_f32_128x64_tn")?,
            gemm_f16_f32_128x64_nn: m_ge.load_function("gemm_f16_f32_128x64_nn")?,
            gemm_f16_f32_128x64_nt: m_ge.load_function("gemm_f16_f32_128x64_nt")?,
            gemm_f16_f32_128x32_tn: m_ge.load_function("gemm_f16_f32_128x32_tn")?,
            gemm_f16_f32_128x32_nn: m_ge.load_function("gemm_f16_f32_128x32_nn")?,
            gemm_f16_f32_128x32_nt: m_ge.load_function("gemm_f16_f32_128x32_nt")?,
            gemm_q8_f16_f32_128x128_tn: m_ge.load_function("gemm_q8_f16_f32_128x128_tn")?,
            gemm_q8_f16_f32_128x64_tn: m_ge.load_function("gemm_q8_f16_f32_128x64_tn")?,
            gemm_q8_f16_f32_128x32_tn: m_ge.load_function("gemm_q8_f16_f32_128x32_tn")?,
            conv1d_causal_implicit_f16_f32_128x128: m_ge.load_function("conv1d_causal_implicit_f16_f32_128x128")?,
            conv1d_causal_implicit_f16_f32_128x64: m_ge.load_function("conv1d_causal_implicit_f16_f32_128x64")?,
            conv1d_causal_implicit_f16_f32_128x32: m_ge.load_function("conv1d_causal_implicit_f16_f32_128x32")?,
        };

        // Pre-allocate minimal scratchpads; grown lazily on demand without zero-fill.
        let w_f16_scratch = unsafe { stream.alloc::<f16>(1)? };          // 2 B (eliminated by W8A16 GEMM)
        let x_f16_scratch = unsafe { stream.alloc::<f16>(64 * 1024)? };  // 128 KB
        let q8_1_qs = unsafe { stream.alloc::<i8>(2 * 4096)? };      // 8 KB
        let q8_1_ds = unsafe { stream.alloc::<f16>(2 * 128)? };      // 512 B
        let q8_1_qs_b = unsafe { stream.alloc::<i8>(2 * 4096)? };    // 8 KB
        let q8_1_ds_b = unsafe { stream.alloc::<f16>(2 * 128)? };    // 512 B
        let glu_f32_scratch = unsafe { stream.alloc::<f32>(2 * 4096)? }; // 32 KB
        let codec_col_f16 = unsafe { stream.alloc::<f16>(1)? };
        let codec_tile_f32 = unsafe { stream.alloc::<f32>(1)? };
        let codec_gemm_f32 = unsafe { stream.alloc::<f32>(1)? };
        let attn_splitk_o = unsafe { stream.alloc::<f32>(32 * 16 * 128)? }; // max 32 Q heads, 16 splits
        let attn_splitk_m = unsafe { stream.alloc::<f32>(32 * 16)? };
        let attn_splitk_l = unsafe { stream.alloc::<f32>(32 * 16)? };
        let zero_bias_null = stream.alloc_zeros::<f32>(1)?;

        Ok(Self {
            ctx,
            stream,
            kernels,
            sm_count,
            l2_cache_bytes,
            max_persisting_l2_bytes,
            max_access_policy_window_bytes,
            w_f16_scratch,
            x_f16_scratch,
            q8_1_qs,
            q8_1_ds,
            q8_1_qs_b,
            q8_1_ds_b,
            glu_f32_scratch,
            codec_col_f16,
            codec_tile_f32,
            codec_gemm_f32,
            attn_splitk_o,
            attn_splitk_m,
            attn_splitk_l,
            zero_bias_null,
        })
    }

    pub fn ensure_w_f16_scratch(&mut self, elems: usize) -> Result<()> {
        if self.w_f16_scratch.len() < elems {
            self.w_f16_scratch = unsafe { self.stream.alloc::<f16>(elems)? };
        }
        Ok(())
    }

    pub fn ensure_x_f16_scratch(&mut self, elems: usize) -> Result<()> {
        if self.x_f16_scratch.len() < elems {
            self.x_f16_scratch = unsafe { self.stream.alloc::<f16>(elems)? };
        }
        Ok(())
    }

    pub fn ensure_q8_1_scratch(&mut self, max_rows: usize, max_dim: usize) -> Result<()> {
        let qs_elems = max_rows * max_dim;
        let ds_elems = max_rows * (max_dim / 32);
        if self.q8_1_qs.len() < qs_elems {
            self.q8_1_qs = unsafe { self.stream.alloc::<i8>(qs_elems)? };
        }
        if self.q8_1_ds.len() < ds_elems {
            self.q8_1_ds = unsafe { self.stream.alloc::<f16>(ds_elems)? };
        }
        if self.q8_1_qs_b.len() < qs_elems {
            self.q8_1_qs_b = unsafe { self.stream.alloc::<i8>(qs_elems)? };
        }
        if self.q8_1_ds_b.len() < ds_elems {
            self.q8_1_ds_b = unsafe { self.stream.alloc::<f16>(ds_elems)? };
        }
        if self.glu_f32_scratch.len() < qs_elems {
            self.glu_f32_scratch = unsafe { self.stream.alloc::<f32>(qs_elems)? };
        }
        Ok(())
    }

    /// Compute the L2-cache pinning byte budget for `CodePredictor` weights.
    /// Returns 0 on small-L2 edge GPUs (< 4 MiB, e.g. Jetson Orin Nano 2 MiB L2)
    /// unless overridden by `QWENTTS_L2_PIN_MB`.
    pub fn code_pred_l2_pin_budget(&self) -> usize {
        if let Ok(raw) = std::env::var("QWENTTS_L2_PIN_MB") {
            if let Ok(mb) = raw.trim().parse::<usize>() {
                let bytes = mb.saturating_mul(1024 * 1024);
                return if self.max_access_policy_window_bytes > 0 {
                    bytes.min(self.max_access_policy_window_bytes)
                } else {
                    bytes
                };
            }
        }
        if self.l2_cache_bytes < 4 * 1024 * 1024 {
            return 0;
        }
        let safe_l2 = (self.l2_cache_bytes * 3) / 4;
        if self.max_persisting_l2_bytes > 0 && self.max_access_policy_window_bytes > 0 {
            safe_l2
                .min(self.max_persisting_l2_bytes)
                .min(self.max_access_policy_window_bytes)
        } else {
            self.l2_cache_bytes / 2
        }
    }

    /// Best-effort configuration of a persisting L2 access policy window covering `[base_ptr, base_ptr + num_bytes)`.
    /// Returns the persisted L2 cache size configured in bytes (or 0 if unsupported/rejected).
    pub fn configure_l2_persisting_window(
        &self,
        base_ptr: cuda_sys::CUdeviceptr,
        num_bytes: usize,
    ) -> usize {
        if num_bytes == 0 || self.max_persisting_l2_bytes == 0 || self.max_access_policy_window_bytes == 0 {
            return 0;
        }
        let window_bytes = num_bytes.min(self.max_access_policy_window_bytes);
        let safe_l2 = (self.l2_cache_bytes * 3) / 4;
        let persist_bytes = window_bytes
            .min(self.max_persisting_l2_bytes)
            .min(if safe_l2 > 0 { safe_l2 } else { window_bytes });
        if persist_bytes == 0 {
            return 0;
        }
        unsafe {
            if self.ctx.bind_to_thread().is_err() {
                return 0;
            }
            if cuda_sys::cuCtxSetLimit(
                cuda_sys::CUlimit::CU_LIMIT_PERSISTING_L2_CACHE_SIZE,
                persist_bytes,
            ) != cuda_sys::CUresult::CUDA_SUCCESS
            {
                return 0;
            }
            let hit_ratio = (persist_bytes as f32 / window_bytes as f32).clamp(0.01, 1.0);
            let attr = cuda_sys::CUstreamAttrValue {
                accessPolicyWindow: cuda_sys::CUaccessPolicyWindow {
                    base_ptr: base_ptr as *mut ::core::ffi::c_void,
                    num_bytes: window_bytes,
                    hitRatio: hit_ratio,
                    hitProp: cuda_sys::CUaccessProperty::CU_ACCESS_PROPERTY_PERSISTING,
                    missProp: cuda_sys::CUaccessProperty::CU_ACCESS_PROPERTY_STREAMING,
                },
            };
            if cuda_sys::cuStreamSetAttribute(
                self.stream.cu_stream(),
                cuda_sys::CUstreamAttrID::CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                &attr,
            ) != cuda_sys::CUresult::CUDA_SUCCESS
            {
                let _ = cuda_sys::cuCtxSetLimit(
                    cuda_sys::CUlimit::CU_LIMIT_PERSISTING_L2_CACHE_SIZE,
                    0,
                );
                return 0;
            }
        }
        persist_bytes
    }

    /// Best-effort reset of the stream's L2 persisting access policy window and context limit.
    pub fn reset_l2_persisting_window(&self) {
        reset_l2_persisting_window_raw(&self.ctx, &self.stream);
    }

    /// Configure L2 persisting policy both on the active stream and explicitly on every
    /// kernel node of a captured `CudaGraph` so replays always enforce `CU_ACCESS_PROPERTY_PERSISTING`.
    pub fn apply_l2_persisting_to_graph(
        &self,
        graph: &CudaGraph,
        base_ptr: cuda_sys::CUdeviceptr,
        num_bytes: usize,
    ) -> usize {
        let persist_bytes = self.configure_l2_persisting_window(base_ptr, num_bytes);
        if persist_bytes == 0 {
            return 0;
        }
        let window_bytes = num_bytes.min(self.max_access_policy_window_bytes);
        let hit_ratio = (persist_bytes as f32 / window_bytes as f32).clamp(0.01, 1.0);
        let kattr = cuda_sys::CUkernelNodeAttrValue {
            accessPolicyWindow: cuda_sys::CUaccessPolicyWindow {
                base_ptr: base_ptr as *mut ::core::ffi::c_void,
                num_bytes: window_bytes,
                hitRatio: hit_ratio,
                hitProp: cuda_sys::CUaccessProperty::CU_ACCESS_PROPERTY_PERSISTING,
                missProp: cuda_sys::CUaccessProperty::CU_ACCESS_PROPERTY_STREAMING,
            },
        };
        unsafe {
            let mut num_nodes: usize = 0;
            if cuda_sys::cuGraphGetNodes(graph.cu_graph(), std::ptr::null_mut(), &mut num_nodes)
                == cuda_sys::CUresult::CUDA_SUCCESS
                && num_nodes > 0
            {
                let mut nodes = vec![std::ptr::null_mut(); num_nodes];
                if cuda_sys::cuGraphGetNodes(graph.cu_graph(), nodes.as_mut_ptr(), &mut num_nodes)
                    == cuda_sys::CUresult::CUDA_SUCCESS
                {
                    let mut stamped = 0usize;
                    for &node in &nodes[..num_nodes] {
                        let mut ntype = cuda_sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_EMPTY;
                        if cuda_sys::cuGraphNodeGetType(node, &mut ntype)
                            == cuda_sys::CUresult::CUDA_SUCCESS
                            && ntype == cuda_sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL
                        {
                            if cuda_sys::cuGraphKernelNodeSetAttribute(
                                node,
                                cuda_sys::CUkernelNodeAttrID::CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW,
                                &kattr,
                            ) == cuda_sys::CUresult::CUDA_SUCCESS
                            {
                                stamped += 1;
                            }
                        }
                    }
                    if stamped > 0 {
                        let mut info = cuda_sys::CUgraphExecUpdateResultInfo {
                            result: cuda_sys::CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_SUCCESS,
                            errorNode: std::ptr::null_mut(),
                            errorFromNode: std::ptr::null_mut(),
                        };
                        let _ = cuda_sys::cuGraphExecUpdate_v2(
                            graph.cu_graph_exec(),
                            graph.cu_graph(),
                            &mut info,
                        );
                    }
                }
            }
        }
        persist_bytes
    }

    pub fn ensure_codec_col_f16(&mut self, elems: usize) -> Result<()> {
        if self.codec_col_f16.len() < elems {
            self.codec_col_f16 = unsafe { self.stream.alloc::<f16>(elems)? };
        }
        Ok(())
    }

    pub fn ensure_codec_tile_f32(&mut self, elems: usize) -> Result<()> {
        if self.codec_tile_f32.len() < elems {
            self.codec_tile_f32 = unsafe { self.stream.alloc::<f32>(elems)? };
        }
        Ok(())
    }

    pub fn ensure_codec_gemm_f32(&mut self, elems: usize) -> Result<()> {
        if self.codec_gemm_f32.len() < elems {
            self.codec_gemm_f32 = unsafe { self.stream.alloc::<f32>(elems)? };
        }
        Ok(())
    }

    /// Returns `(free_bytes, total_bytes)` on the active CUDA device.
    pub fn mem_info(&self) -> Result<(usize, usize)> {
        self.ctx.bind_to_thread()?;
        Ok(self.ctx.mem_get_info()?)
    }

    /// Returns the active CUDA device name.
    pub fn device_name(&self) -> Result<String> {
        Ok(self.ctx.name()?)
    }

    /// Returns the active CUDA device compute capability `(major, minor)`.
    pub fn compute_capability(&self) -> Result<(i32, i32)> {
        Ok(self.ctx.compute_capability()?)
    }

    pub fn upload_f32(&self, data: &[f32]) -> Result<CudaSlice<f32>> {
        Ok(self.stream.clone_htod(data)?)
    }

    pub fn upload_f16(&self, data: &[f16]) -> Result<CudaSlice<f16>> {
        Ok(self.stream.clone_htod(data)?)
    }

    pub fn upload_gguf_f32(&self, gf: &GgufFile, name: &str) -> Result<CudaSlice<f32>> {
        let v = gf.tensor_to_f32_vec(name)?;
        self.upload_f32(&v)
    }

    pub fn upload_gguf_f16(&self, gf: &GgufFile, name: &str) -> Result<CudaSlice<f16>> {
        let v = gf.tensor_to_f16_vec(name)?;
        self.upload_f16(&v)
    }

    pub fn upload_q8_0_as_soa(
        &self,
        raw_bytes: &[u8],
        nrows: usize,
        ncols: usize,
    ) -> Result<Q8SoaMatrix> {
        if ncols % 32 != 0 {
            bail!("upload_q8_0_as_soa: ncols ({ncols}) must be multiple of 32");
        }
        let nb = ncols / 32;
        let expected = nrows * nb * 34;
        if raw_bytes.len() != expected {
            bail!(
                "upload_q8_0_as_soa: byte len {} != expected {expected} (nrows={nrows}, ncols={ncols})",
                raw_bytes.len()
            );
        }

        let raw_dev = self.stream.clone_htod(raw_bytes)?;
        let mut qs = self.stream.alloc_zeros::<i8>(nrows * ncols)?;
        let mut ds = self.stream.alloc_zeros::<f16>(nrows * nb)?;

        let total_blocks = (nrows * nb) as u32;
        let threads = 256u32;
        let blocks = total_blocks.div_ceil(threads).min(65535);
        let cfg = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let nr = nrows as i32;
        let nc = ncols as i32;
        unsafe {
            self.stream
                .launch_builder(&self.kernels.q8_0_repack_to_soa)
                .arg(&raw_dev)
                .arg(&mut qs)
                .arg(&mut ds)
                .arg(&nr)
                .arg(&nc)
                .launch(cfg)?;
        }
        // `raw_dev` dropped here (wait for repack kernel on this stream).
        self.stream.synchronize()?;
        Ok(Q8SoaMatrix::new(qs, ds, nrows, ncols))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_q8_0_as_soa_into_arena(
        &self,
        raw_bytes: &[u8],
        nrows: usize,
        ncols: usize,
        arena_base: cuda_sys::CUdeviceptr,
        offset: &mut usize,
        arena_len: usize,
    ) -> Result<Q8SoaMatrix> {
        if ncols % 32 != 0 {
            bail!("upload_q8_0_as_soa_into_arena: ncols ({ncols}) must be multiple of 32");
        }
        let nb = ncols / 32;
        let expected = nrows * nb * 34;
        if raw_bytes.len() != expected {
            bail!(
                "upload_q8_0_as_soa_into_arena: byte len {} != expected {expected} (nrows={nrows}, ncols={ncols})",
                raw_bytes.len()
            );
        }
        let (qs_aligned, ds_aligned) = Q8SoaMatrix::aligned_soa_bytes(nrows, ncols);
        if *offset + qs_aligned + ds_aligned > arena_len {
            bail!(
                "upload_q8_0_as_soa_into_arena: arena overflow ({} + {} + {} > {})",
                *offset,
                qs_aligned,
                ds_aligned,
                arena_len
            );
        }
        let qs_ptr = arena_base + (*offset as u64);
        let ds_ptr = qs_ptr + (qs_aligned as u64);
        *offset += qs_aligned + ds_aligned;

        let raw_dev = self.stream.clone_htod(raw_bytes)?;
        let total_blocks = (nrows * nb) as u32;
        let threads = 256u32;
        let blocks = total_blocks.div_ceil(threads).min(65535);
        let cfg = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let nr = nrows as i32;
        let nc = ncols as i32;
        unsafe {
            self.stream
                .launch_builder(&self.kernels.q8_0_repack_to_soa)
                .arg(&raw_dev)
                .arg(&qs_ptr)
                .arg(&ds_ptr)
                .arg(&nr)
                .arg(&nc)
                .launch(cfg)?;
        }
        self.stream.synchronize()?;

        // Tiny placeholder slices; actual device addresses come from `arena_ptrs`.
        let qs = unsafe { self.stream.alloc::<i8>(1)? };
        let ds = unsafe { self.stream.alloc::<f16>(1)? };
        Ok(Q8SoaMatrix {
            qs,
            ds,
            nrows,
            ncols,
            arena_ptrs: Some((qs_ptr, ds_ptr)),
            l2_cached: true,
        })
    }

    pub fn load_linear_q8_into_arena(
        &self,
        gf: &GgufFile,
        name: &str,
        arena_base: cuda_sys::CUdeviceptr,
        offset: &mut usize,
        arena_len: usize,
    ) -> Result<Q8SoaMatrix> {
        let info = gf.tensor_info(name)?;
        if info.dims.len() != 2 {
            bail!("expected 2D tensor for '{name}', got {:?}", info.dims);
        }
        let ncols = info.dims[0];
        let nrows = info.dims[1];
        if info.dtype != GgmlType::Q8_0 {
            bail!(
                "expected Q8_0 for '{name}', got {:?} (Stage 1 supports Q8_0 linear weights)",
                info.dtype
            );
        }
        let raw = gf.tensor_bytes(name)?;
        self.upload_q8_0_as_soa_into_arena(raw, nrows, ncols, arena_base, offset, arena_len)
    }

    pub fn load_linear_q8(&self, gf: &GgufFile, name: &str) -> Result<Q8SoaMatrix> {
        let info = gf.tensor_info(name)?;
        if info.dims.len() != 2 {
            bail!("expected 2D tensor for '{name}', got {:?}", info.dims);
        }
        let ncols = info.dims[0];
        let nrows = info.dims[1];
        if info.dtype != GgmlType::Q8_0 {
            bail!(
                "expected Q8_0 for '{name}', got {:?} (Stage 1 supports Q8_0 linear weights)",
                info.dtype
            );
        }
        let raw = gf.tensor_bytes(name)?;
        self.upload_q8_0_as_soa(raw, nrows, ncols)
    }

    pub fn load_linear_any(&self, gf: &GgufFile, name: &str) -> Result<LinearWeight> {
        let info = gf.tensor_info(name)?;
        if info.dims.len() != 2 {
            bail!("expected 2D tensor for '{name}', got {:?}", info.dims);
        }
        let ncols = info.dims[0];
        let nrows = info.dims[1];
        match info.dtype {
            GgmlType::Q8_0 => {
                let m = self.upload_q8_0_as_soa(gf.tensor_bytes(name)?, nrows, ncols)?;
                Ok(LinearWeight::Q8Soa(m))
            }
            GgmlType::F16 | GgmlType::F32 | GgmlType::BF16 => {
                let data = self.upload_gguf_f16(gf, name)?;
                Ok(LinearWeight::F16 { data, nrows, ncols })
            }
        }
    }
}

pub(crate) fn reset_l2_persisting_window_raw(ctx: &CudaContext, stream: &CudaStream) {
    unsafe {
        if ctx.bind_to_thread().is_err() {
            return;
        }
        let attr = cuda_sys::CUstreamAttrValue {
            accessPolicyWindow: cuda_sys::CUaccessPolicyWindow {
                base_ptr: std::ptr::null_mut(),
                num_bytes: 0,
                hitRatio: 0.0,
                hitProp: cuda_sys::CUaccessProperty::CU_ACCESS_PROPERTY_NORMAL,
                missProp: cuda_sys::CUaccessProperty::CU_ACCESS_PROPERTY_NORMAL,
            },
        };
        let _ = cuda_sys::cuStreamSetAttribute(
            stream.cu_stream(),
            cuda_sys::CUstreamAttrID::CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW,
            &attr,
        );
        let _ = cuda_sys::cuCtxResetPersistingL2Cache();
        let _ = cuda_sys::cuCtxSetLimit(
            cuda_sys::CUlimit::CU_LIMIT_PERSISTING_L2_CACHE_SIZE,
            0,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_ptx_bundle_unpacks_all_modules() {
        let [q8, tr, co, sm75, sm80] = unpack_ptx_bundle(PTX_BUNDLE).unwrap();
        assert!(q8.contains(".entry gemv_q8_0_soa_n1"));
        assert!(tr.contains(".entry sample_talker_c0_f32"));
        assert!(co.contains(".entry conv1d_oc1_k7_hist_clamp_f32"));
        assert!(sm75.contains(".entry gemm_q8_f16_f32_128x128_tn"));
        assert!(sm80.contains(".entry conv1d_causal_implicit_f16_f32_128x128"));
    }
}
