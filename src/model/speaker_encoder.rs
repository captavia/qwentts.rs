use crate::audio::{compute_log_mel_128, load_wav_24k_mono};
use crate::cuda::ops;
use crate::cuda::CudaRuntime;
use crate::gguf::GgufFile;
use anyhow::{bail, Result};
use cudarc::driver::CudaSlice;
use half::f16;
use std::path::Path;

struct TdnnGpu {
    w_f16: CudaSlice<f16>,
    b: CudaSlice<f32>,
    k: usize,
    in_c: usize,
    out_c: usize,
}

struct SeCpu {
    conv1_w: Vec<f32>, // [se_c, c]
    conv1_b: Vec<f32>, // [se_c]
    conv2_w: Vec<f32>, // [c, se_c]
    conv2_b: Vec<f32>, // [c]
    c: usize,
    se_c: usize,
}

struct Res2NetGpu {
    convs: Vec<TdnnGpu>, // 7 branches
}

struct EcapaBlock {
    tdnn1: TdnnGpu,
    res2net: Res2NetGpu,
    tdnn2: TdnnGpu,
    se: SeCpu,
    dilation: usize,
}

struct AspCpu {
    tdnn_w: Vec<f32>, // [attn_c, 3*mfa_c]
    tdnn_b: Vec<f32>, // [attn_c]
    conv_w: Vec<f32>, // [mfa_c, attn_c]
    conv_b: Vec<f32>, // [mfa_c]
    mfa_c: usize,
    attn_c: usize,
}

pub struct SpeakerEncoder {
    pub enc_dim: usize,
    pub sample_rate: u32,
    pub mel_dim: usize,
    hidden: usize,
    mfa_hidden: usize,
    conv0: TdnnGpu,
    blocks: [EcapaBlock; 3],
    mfa: TdnnGpu,
    asp: AspCpu,
    fc_w: Vec<f32>, // [enc_dim, 2*mfa_c]
    fc_b: Vec<f32>, // [enc_dim]
}

fn load_tdnn_gpu(rt: &CudaRuntime, gf: &GgufFile, prefix: &str) -> Result<TdnnGpu> {
    let w_name = format!("{prefix}.weight");
    let b_name = format!("{prefix}.bias");
    let info = gf.tensor_info(&w_name)?;
    if info.dims.len() != 3 {
        bail!("expected 3D tensor for '{w_name}', got {:?}", info.dims);
    }
    let k = info.dims[0];
    let in_c = info.dims[1];
    let out_c = info.dims[2];
    let w_f16 = rt.upload_gguf_f16(gf, &w_name)?;
    let b = rt.upload_gguf_f32(gf, &b_name)?;
    Ok(TdnnGpu {
        w_f16,
        b,
        k,
        in_c,
        out_c,
    })
}

fn load_se_cpu(gf: &GgufFile, prefix: &str) -> Result<SeCpu> {
    let c1w_name = format!("{prefix}.conv1.weight");
    let info = gf.tensor_info(&c1w_name)?;
    let c = info.dims[1];
    let se_c = info.dims[2];
    Ok(SeCpu {
        conv1_w: gf.tensor_to_f32_vec(&c1w_name)?,
        conv1_b: gf.tensor_to_f32_vec(&format!("{prefix}.conv1.bias"))?,
        conv2_w: gf.tensor_to_f32_vec(&format!("{prefix}.conv2.weight"))?,
        conv2_b: gf.tensor_to_f32_vec(&format!("{prefix}.conv2.bias"))?,
        c,
        se_c,
    })
}

fn load_block(rt: &CudaRuntime, gf: &GgufFile, idx: usize, dilation: usize) -> Result<EcapaBlock> {
    let p = format!("spk_enc.blk.{idx}");
    let tdnn1 = load_tdnn_gpu(rt, gf, &format!("{p}.tdnn1"))?;
    let mut convs = Vec::with_capacity(7);
    for i in 0..7 {
        convs.push(load_tdnn_gpu(rt, gf, &format!("{p}.res2net.{i}"))?);
    }
    let tdnn2 = load_tdnn_gpu(rt, gf, &format!("{p}.tdnn2"))?;
    let se = load_se_cpu(gf, &format!("{p}.se"))?;
    Ok(EcapaBlock {
        tdnn1,
        res2net: Res2NetGpu { convs },
        tdnn2,
        se,
        dilation,
    })
}

fn cpu_linear_1d(w: &[f32], b: &[f32], x: &[f32], in_c: usize, out_c: usize, out: &mut [f32]) {
    for o in 0..out_c {
        let row = &w[o * in_c..(o + 1) * in_c];
        let mut acc = b[o];
        for i in 0..in_c {
            acc += row[i] * x[i];
        }
        out[o] = acc;
    }
}

impl SpeakerEncoder {
    pub fn load(rt: &CudaRuntime, gf: &GgufFile) -> Result<Self> {
        if !gf.has_tensor("spk_enc.conv0.weight") {
            bail!("model GGUF does not contain spk_enc.* tensors (Base model required for add-ref)");
        }
        let enc_dim = gf.get_u32("qwen3-tts.spk_enc.embedding_length")? as usize;
        let sample_rate = gf.get_u32("qwen3-tts.spk_enc.sample_rate")?;
        let mel_dim = 128usize;
        let hidden = 512usize;
        let mfa_hidden = 1536usize;

        let conv0 = load_tdnn_gpu(rt, gf, "spk_enc.conv0")?;
        let blk1 = load_block(rt, gf, 1, 2)?;
        let blk2 = load_block(rt, gf, 2, 3)?;
        let blk3 = load_block(rt, gf, 3, 4)?;
        let mfa = load_tdnn_gpu(rt, gf, "spk_enc.mfa")?;

        let asp_tdnn_info = gf.tensor_info("spk_enc.asp.tdnn.weight")?;
        let attn_c = asp_tdnn_info.dims[2];
        let asp = AspCpu {
            tdnn_w: gf.tensor_to_f32_vec("spk_enc.asp.tdnn.weight")?,
            tdnn_b: gf.tensor_to_f32_vec("spk_enc.asp.tdnn.bias")?,
            conv_w: gf.tensor_to_f32_vec("spk_enc.asp.conv.weight")?,
            conv_b: gf.tensor_to_f32_vec("spk_enc.asp.conv.bias")?,
            mfa_c: mfa_hidden,
            attn_c,
        };

        let fc_w = gf.tensor_to_f32_vec("spk_enc.fc.weight")?;
        let fc_b = gf.tensor_to_f32_vec("spk_enc.fc.bias")?;

        Ok(Self {
            enc_dim,
            sample_rate,
            mel_dim,
            hidden,
            mfa_hidden,
            conv0,
            blocks: [blk1, blk2, blk3],
            mfa,
            asp,
            fc_w,
            fc_b,
        })
    }

    fn run_tdnn(
        &self,
        rt: &mut CudaRuntime,
        tdnn: &TdnnGpu,
        x_ct: &CudaSlice<f32>,
        y_ct: &mut CudaSlice<f32>,
        dilation: usize,
        t: usize,
    ) -> Result<()> {
        ops::conv1d_reflect_f16(
            rt,
            x_ct,
            &tdnn.w_f16,
            &tdnn.b,
            y_ct,
            tdnn.in_c,
            tdnn.out_c,
            tdnn.k,
            dilation,
            t,
        )?;
        ops::relu_inplace_f32(rt, y_ct, tdnn.out_c * t)?;
        Ok(())
    }

    fn run_se_cpu(
        &self,
        rt: &CudaRuntime,
        se: &SeCpu,
        x_ct: &mut CudaSlice<f32>,
        t: usize,
    ) -> Result<()> {
        let mut host = rt.stream.clone_dtoh(x_ct)?;
        let c = se.c;
        let inv_t = 1.0f32 / (t as f32);
        let mut mean = vec![0.0f32; c];
        for ch in 0..c {
            let row = &host[ch * t..(ch + 1) * t];
            let s: f32 = row.iter().copied().sum();
            mean[ch] = s * inv_t;
        }
        let mut h = vec![0.0f32; se.se_c];
        cpu_linear_1d(&se.conv1_w, &se.conv1_b, &mean, c, se.se_c, &mut h);
        for v in &mut h {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
        let mut gate = vec![0.0f32; c];
        cpu_linear_1d(&se.conv2_w, &se.conv2_b, &h, se.se_c, c, &mut gate);
        for ch in 0..c {
            let g = 1.0f32 / (1.0f32 + (-gate[ch]).exp());
            let row = &mut host[ch * t..(ch + 1) * t];
            for v in row.iter_mut() {
                *v *= g;
            }
        }
        rt.stream.memcpy_htod(&host, x_ct)?;
        Ok(())
    }

    fn run_block(
        &self,
        rt: &mut CudaRuntime,
        blk: &EcapaBlock,
        x_ct: &CudaSlice<f32>,
        out_ct: &mut CudaSlice<f32>,
        t: usize,
    ) -> Result<()> {
        let c = self.hidden;
        let cs = c / 8;
        let mut h1 = unsafe { rt.stream.alloc::<f32>(c * t)? };
        self.run_tdnn(rt, &blk.tdnn1, x_ct, &mut h1, 1, t)?;

        // Res2Net 8-branch (channel-major: each chunk of cs channels is contiguous).
        let mut r2 = unsafe { rt.stream.alloc::<f32>(c * t)? };
        let chunk_elems = cs * t;
        let mut prev = unsafe { rt.stream.alloc::<f32>(chunk_elems)? };
        let mut inp = unsafe { rt.stream.alloc::<f32>(chunk_elems)? };
        let mut cur_out = unsafe { rt.stream.alloc::<f32>(chunk_elems)? };

        for i in 0..8 {
            let off = i * chunk_elems;
            let src_slice = h1.slice(off..off + chunk_elems);
            if i == 0 {
                let mut dst_slice = r2.slice_mut(off..off + chunk_elems);
                rt.stream.memcpy_dtod(&src_slice, &mut dst_slice)?;
                continue;
            }
            if i == 1 {
                rt.stream.memcpy_dtod(&src_slice, &mut inp)?;
            } else {
                // inp = src_slice + prev
                let mut tmp = unsafe { rt.stream.alloc::<f32>(chunk_elems)? };
                rt.stream.memcpy_dtod(&src_slice, &mut tmp)?;
                ops::add_f32(rt, &tmp, &prev, &mut inp, chunk_elems)?;
            }
            self.run_tdnn(rt, &blk.res2net.convs[i - 1], &inp, &mut cur_out, blk.dilation, t)?;
            let mut dst_slice = r2.slice_mut(off..off + chunk_elems);
            rt.stream.memcpy_dtod(&cur_out, &mut dst_slice)?;
            std::mem::swap(&mut prev, &mut cur_out);
        }

        let mut h2 = unsafe { rt.stream.alloc::<f32>(c * t)? };
        self.run_tdnn(rt, &blk.tdnn2, &r2, &mut h2, 1, t)?;
        self.run_se_cpu(rt, &blk.se, &mut h2, t)?;
        ops::add_f32(rt, &h2, x_ct, out_ct, c * t)?;
        Ok(())
    }

    fn run_asp_fc_cpu(&self, mfa_ct: &[f32], t: usize) -> Vec<f32> {
        let c = self.asp.mfa_c;
        let attn_c = self.asp.attn_c;
        let inv_t = 1.0f32 / (t as f32);

        let mut mean = vec![0.0f32; c];
        let mut std_v = vec![0.0f32; c];
        for ch in 0..c {
            let row = &mfa_ct[ch * t..(ch + 1) * t];
            let m: f32 = row.iter().copied().sum::<f32>() * inv_t;
            mean[ch] = m;
            let mut var = 0.0f32;
            for &v in row {
                let d = v - m;
                var += d * d;
            }
            std_v[ch] = (var * inv_t + 1e-12f32).sqrt();
        }

        // Compute attention logits [C, T] in channel-major order.
        let mut logits = vec![0.0f32; c * t];
        let mut cat = vec![0.0f32; 3 * c];
        cat[c..2 * c].copy_from_slice(&mean);
        cat[2 * c..3 * c].copy_from_slice(&std_v);
        let mut h = vec![0.0f32; attn_c];
        let mut a = vec![0.0f32; c];

        for ti in 0..t {
            for ch in 0..c {
                cat[ch] = mfa_ct[ch * t + ti];
            }
            cpu_linear_1d(&self.asp.tdnn_w, &self.asp.tdnn_b, &cat, 3 * c, attn_c, &mut h);
            // CRITICAL: upstream applies ReLU then tanh on asp.tdnn output.
            for v in &mut h {
                let r = if *v > 0.0 { *v } else { 0.0 };
                *v = r.tanh();
            }
            cpu_linear_1d(&self.asp.conv_w, &self.asp.conv_b, &h, attn_c, c, &mut a);
            for ch in 0..c {
                logits[ch * t + ti] = a[ch];
            }
        }

        // Softmax over T per channel, then weighted mean and std.
        let mut stats = vec![0.0f32; 2 * c];
        let mut w = vec![0.0f32; t];
        for ch in 0..c {
            let row_l = &logits[ch * t..(ch + 1) * t];
            let row_x = &mfa_ct[ch * t..(ch + 1) * t];
            let mut mx = f32::NEG_INFINITY;
            for &v in row_l {
                if v > mx {
                    mx = v;
                }
            }
            let mut s = 0.0f32;
            for ti in 0..t {
                let e = (row_l[ti] - mx).exp();
                w[ti] = e;
                s += e;
            }
            let inv_s = 1.0f32 / s;
            let mut wm = 0.0f32;
            for ti in 0..t {
                let wt = w[ti] * inv_s;
                w[ti] = wt;
                wm += wt * row_x[ti];
            }
            let mut wvar = 0.0f32;
            for ti in 0..t {
                let d = row_x[ti] - wm;
                wvar += w[ti] * d * d;
            }
            stats[ch] = wm;
            stats[c + ch] = (wvar + 1e-12f32).sqrt();
        }

        let mut emb = vec![0.0f32; self.enc_dim];
        cpu_linear_1d(&self.fc_w, &self.fc_b, &stats, 2 * c, self.enc_dim, &mut emb);
        emb
    }

    pub fn extract_from_audio_24k(
        &self,
        rt: &mut CudaRuntime,
        audio_24k: &[f32],
    ) -> Result<Vec<f32>> {
        let (mel_tc, t) = compute_log_mel_128(audio_24k, self.sample_rate)?;
        if t == 0 {
            bail!("mel spectrogram produced 0 frames");
        }
        // Transpose [T, 128] -> [128, T] channel-major.
        let mut mel_ct = vec![0.0f32; self.mel_dim * t];
        for ti in 0..t {
            for m in 0..self.mel_dim {
                mel_ct[m * t + ti] = mel_tc[ti * self.mel_dim + m];
            }
        }
        let d_mel = rt.upload_f32(&mel_ct)?;
        let c = self.hidden;
        let mut x0 = unsafe { rt.stream.alloc::<f32>(c * t)? };
        self.run_tdnn(rt, &self.conv0, &d_mel, &mut x0, 1, t)?;

        let mut b1 = unsafe { rt.stream.alloc::<f32>(c * t)? };
        let mut b2 = unsafe { rt.stream.alloc::<f32>(c * t)? };
        let mut b3 = unsafe { rt.stream.alloc::<f32>(c * t)? };
        self.run_block(rt, &self.blocks[0], &x0, &mut b1, t)?;
        self.run_block(rt, &self.blocks[1], &b1, &mut b2, t)?;
        self.run_block(rt, &self.blocks[2], &b2, &mut b3, t)?;

        // Concat [b1, b2, b3] along channel -> [1536, T].
        let mut cat = unsafe { rt.stream.alloc::<f32>(self.mfa_hidden * t)? };
        let ct = c * t;
        {
            let mut s0 = cat.slice_mut(0..ct);
            rt.stream.memcpy_dtod(&b1, &mut s0)?;
        }
        {
            let mut s1 = cat.slice_mut(ct..2 * ct);
            rt.stream.memcpy_dtod(&b2, &mut s1)?;
        }
        {
            let mut s2 = cat.slice_mut(2 * ct..3 * ct);
            rt.stream.memcpy_dtod(&b3, &mut s2)?;
        }

        let mut mfa_out = unsafe { rt.stream.alloc::<f32>(self.mfa_hidden * t)? };
        self.run_tdnn(rt, &self.mfa, &cat, &mut mfa_out, 1, t)?;
        let mfa_host = rt.stream.clone_dtoh(&mfa_out)?;
        Ok(self.run_asp_fc_cpu(&mfa_host, t))
    }

    pub fn extract_from_wav_path(
        &self,
        rt: &mut CudaRuntime,
        wav_path: impl AsRef<Path>,
    ) -> Result<Vec<f32>> {
        let audio = load_wav_24k_mono(wav_path)?;
        self.extract_from_audio_24k(rt, &audio)
    }
}
