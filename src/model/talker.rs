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

struct TalkerPrefillWorkspace {
    t_cap: usize,
    attn_t_cap: usize,
    norm: CudaSlice<f32>,
    q: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    attn: CudaSlice<f32>,
    proj: CudaSlice<f32>,
    res: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    up: CudaSlice<f32>,
    mid: CudaSlice<f32>,
    qg: Option<CudaSlice<f16>>,
    sc: Option<CudaSlice<f32>>,
    pr: Option<CudaSlice<f16>>,
    og: Option<CudaSlice<f32>>,
}

impl TalkerPrefillWorkspace {
    fn new(rt: &CudaRuntime) -> Result<Self> {
        let one_f32 = || unsafe { rt.stream.alloc::<f32>(1) };
        Ok(Self {
            t_cap: 0,
            attn_t_cap: 0,
            norm: one_f32()?,
            q: one_f32()?,
            k: one_f32()?,
            v: one_f32()?,
            attn: one_f32()?,
            proj: one_f32()?,
            res: one_f32()?,
            gate: one_f32()?,
            up: one_f32()?,
            mid: one_f32()?,
            qg: None,
            sc: None,
            pr: None,
            og: None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure(
        &mut self,
        rt: &CudaRuntime,
        t_ctx: usize,
        hidden: usize,
        q_dim: usize,
        kv_dim: usize,
        inter: usize,
        use_wmma_attn: bool,
        n_head_kv: usize,
        group: usize,
        head_dim: usize,
    ) -> Result<()> {
        let shrink = self.t_cap > 256 && t_ctx <= 128;
        if t_ctx > self.t_cap || shrink {
            let cap = if shrink { 128 } else { t_ctx.max(64) };
            self.norm = unsafe { rt.stream.alloc::<f32>(cap * hidden)? };
            self.q = unsafe { rt.stream.alloc::<f32>(cap * q_dim)? };
            self.k = unsafe { rt.stream.alloc::<f32>(cap * kv_dim)? };
            self.v = unsafe { rt.stream.alloc::<f32>(cap * kv_dim)? };
            self.attn = unsafe { rt.stream.alloc::<f32>(cap * q_dim)? };
            self.proj = unsafe { rt.stream.alloc::<f32>(cap * hidden)? };
            self.res = unsafe { rt.stream.alloc::<f32>(cap * hidden)? };
            self.gate = unsafe { rt.stream.alloc::<f32>(cap * inter)? };
            self.up = unsafe { rt.stream.alloc::<f32>(cap * inter)? };
            self.mid = unsafe { rt.stream.alloc::<f32>(cap * inter)? };
            self.t_cap = cap;
        }
        if use_wmma_attn {
            let t_pad = (t_ctx + 31) & !31;
            let shrink_attn = self.attn_t_cap > 256 && t_pad <= 128;
            if t_pad > self.attn_t_cap || shrink_attn {
                let acap = if shrink_attn { 128 } else { t_pad };
                self.qg = Some(unsafe { rt.stream.alloc::<f16>(n_head_kv * group * acap * head_dim)? });
                self.sc = Some(unsafe { rt.stream.alloc::<f32>(n_head_kv * group * acap * acap)? });
                self.pr = Some(unsafe { rt.stream.alloc::<f16>(n_head_kv * group * acap * acap)? });
                self.og = Some(unsafe { rt.stream.alloc::<f32>(n_head_kv * group * acap * head_dim)? });
                self.attn_t_cap = acap;
            }
        }
        Ok(())
    }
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
    pub kv_cap: usize,
    pub model_type: String,
    pub model_size: String,

    pub codec_specials: CodecSpecials,
    pub text_specials: TextSpecials,
    pub languages: Vec<LanguageEntry>,
    pub speakers: Vec<SpeakerEntry>,
    pub gen_defaults: GenerationDefaults,
    pub prompt_cache: Option<PromptCache>,
    ref_emb_cache: Option<(u64, usize, Vec<f32>)>,

    pub codec_embd: Q8SoaMatrix,
    pub codec_head: Q8SoaMatrix,
    pub output_norm: CudaSlice<f32>,
    pub text_proj_fc1_w: Q8SoaMatrix,
    pub text_proj_fc1_b: CudaSlice<f32>,
    pub text_proj_fc2_w: Q8SoaMatrix,
    pub text_proj_fc2_b: CudaSlice<f32>,
    pub layers: Vec<TalkerLayer>,

    // Dynamic F16 KV cache per layer: [n_head_kv, kv_cap, head_dim]
    pub k_cache: Vec<CudaSlice<f16>>,
    pub v_cache: Vec<CudaSlice<f16>>,
    pub kv_len: usize,

    // Precomputed NEOX RoPE tables: [max_seq_len, head_dim / 2]
    d_rope_cos: CudaSlice<f32>,
    d_rope_sin: CudaSlice<f32>,

    // Hidden bridge [hidden_size] & step counter shared with CodePredictor
    pub hidden_bridge: CudaSlice<f32>,
    pub d_step: CudaSlice<i32>,
    pub d_logits: CudaSlice<f32>,

    // Fixed device buffers for zero-H2D CUDA Graph decode replay
    d_pos: CudaSlice<i32>,
    d_t_trailing: CudaSlice<i32>,
    d_trailing_text: CudaSlice<f32>,
    trailing_cap_rows: usize,
    d_tts_pad: CudaSlice<f32>,
    d_prev_codes: CudaSlice<i32>,
    d_overlay: CudaSlice<f32>,
    d_embed_qs_ptrs: Option<CudaSlice<u64>>,
    d_embed_ds_ptrs: Option<CudaSlice<u64>>,
    decode_graph: Option<CudaGraph>,
    captured_codes_ptr: u64,
    decode_graph_legacy: Option<CudaGraph>,

    // Reusable prefill & decode buffers
    prefill_ws: TalkerPrefillWorkspace,
    d_x: CudaSlice<f32>,
    d_q: CudaSlice<f32>,
    d_k: CudaSlice<f32>,
    d_v: CudaSlice<f32>,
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
        // Start with dynamic initial KV capacity of 512 (saves 87.5% KV VRAM for normal utterances).
        let kv_cap = 512usize.min(max_seq_len).max(32);
        let kv_elems = n_head_kv * kv_cap * head_dim;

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

        let q_dim = n_head_q * head_dim;
        let kv_dim = n_head_kv * head_dim;
        let trailing_cap_rows = 256usize;
        let prefill_ws = TalkerPrefillWorkspace::new(rt)?;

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
            kv_cap,
            model_type,
            model_size,
            codec_specials,
            text_specials,
            languages,
            speakers,
            gen_defaults,
            prompt_cache: None,
            ref_emb_cache: None,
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
            d_rope_cos,
            d_rope_sin,
            hidden_bridge: rt.stream.alloc_zeros::<f32>(hidden_size)?,
            d_step: rt.stream.alloc_zeros::<i32>(1)?,
            d_logits: rt.stream.alloc_zeros::<f32>(vocab_size)?,
            d_pos: rt.stream.alloc_zeros::<i32>(1)?,
            d_t_trailing: rt.stream.alloc_zeros::<i32>(1)?,
            d_trailing_text: unsafe { rt.stream.alloc::<f32>(trailing_cap_rows * hidden_size)? },
            trailing_cap_rows,
            d_tts_pad: rt.stream.alloc_zeros::<f32>(hidden_size)?,
            d_prev_codes: rt.stream.alloc_zeros::<i32>(num_code_groups)?,
            d_overlay: rt.stream.alloc_zeros::<f32>(hidden_size)?,
            d_embed_qs_ptrs: None,
            d_embed_ds_ptrs: None,
            decode_graph: None,
            captured_codes_ptr: 0,
            decode_graph_legacy: None,
            prefill_ws,
            d_x: rt.stream.alloc_zeros::<f32>(hidden_size)?,
            d_q: rt.stream.alloc_zeros::<f32>(q_dim)?,
            d_k: rt.stream.alloc_zeros::<f32>(kv_dim)?,
            d_v: rt.stream.alloc_zeros::<f32>(kv_dim)?,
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
        self.decode_graph_legacy = None;
        Ok(())
    }

    pub fn get_or_compute_ref_emb(
        &mut self,
        rt: &CudaRuntime,
        cp_codec_embds: &[Q8SoaMatrix],
        ref_codes_kt: &[i32],
        ref_t: usize,
    ) -> Result<Vec<f32>> {
        let hash = fnv1a_i32_hash(ref_codes_kt);
        if let Some((cached_hash, cached_t, ref cached_emb)) = self.ref_emb_cache {
            if cached_hash == hash && cached_t == ref_t {
                return Ok(cached_emb.clone());
            }
        }
        let emb = ops::sum_ref_codes_batch(
            rt,
            &self.codec_embd,
            cp_codec_embds,
            ref_codes_kt,
            ref_t,
            self.num_code_groups,
        )?;
        self.ref_emb_cache = Some((hash, ref_t, emb.clone()));
        Ok(emb)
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

    /// Run prefill leaving logits on device (`self.d_logits`) and `hidden_bridge` ready.
    pub fn prefill_device(
        &mut self,
        rt: &mut CudaRuntime,
        input_embed: &[f32],
        t_ctx: usize,
    ) -> Result<()> {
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
        let group = self.n_head_q / self.n_head_kv;

        let use_f16_share = t_ctx > 2;
        let use_wmma_attn =
            t_ctx > 16 && t_ctx <= 1024 && self.n_head_q == 2 * self.n_head_kv;
        let t_pad = (t_ctx + 31) & !31;
        let needed = (t_ctx + 64)
            .max(if use_wmma_attn { t_pad } else { 0 })
            .min(self.max_seq_len.max(if use_wmma_attn { t_pad } else { 0 }));
        let shrink_kv = self.kv_cap > 1024 && needed <= 512;
        if needed > self.kv_cap || shrink_kv {
            let new_cap = if needed <= 512 {
                512.min(self.max_seq_len).max(if use_wmma_attn { t_pad } else { 32 })
            } else {
                needed
                    .next_power_of_two()
                    .min(self.max_seq_len)
                    .max(if use_wmma_attn { t_pad } else { 32 })
            };
            self.k_cache.clear();
            self.v_cache.clear();
            let kv_elems = self.n_head_kv * new_cap * self.head_dim;
            for _ in 0..self.num_layers {
                self.k_cache.push(rt.stream.alloc_zeros::<f16>(kv_elems)?);
                self.v_cache.push(rt.stream.alloc_zeros::<f16>(kv_elems)?);
            }
            self.kv_cap = new_cap;
            self.decode_graph = None;
            self.decode_graph_legacy = None;
        }

        let max_dim = self.intermediate_size.max(q_dim).max(hidden);
        rt.ensure_q8_1_scratch(1, max_dim)?;
        self.prefill_ws.ensure(
            rt,
            t_ctx,
            hidden,
            q_dim,
            kv_dim,
            inter,
            use_wmma_attn,
            self.n_head_kv,
            group,
            self.head_dim,
        )?;

        let mut x = rt.upload_f32(input_embed)?;
        let ws = &mut self.prefill_ws;

        for l in 0..self.num_layers {
            let layer = &self.layers[l];
            ops::rms_norm_f32(rt, &x, &layer.attn_norm, &mut ws.norm, t_ctx, hidden, self.rms_eps)?;
            if use_f16_share {
                ops::cast_x_to_f16_scratch(rt, &ws.norm, t_ctx * hidden)?;
                ops::linear_q8_soa_from_f16_x(rt, &layer.attn_q, None, &mut ws.q, t_ctx)?;
                ops::linear_q8_soa_from_f16_x(rt, &layer.attn_k, None, &mut ws.k, t_ctx)?;
                ops::linear_q8_soa_from_f16_x(rt, &layer.attn_v, None, &mut ws.v, t_ctx)?;
            } else {
                ops::linear_q8_soa(rt, &layer.attn_q, &ws.norm, None, &mut ws.q, t_ctx)?;
                ops::linear_q8_soa(rt, &layer.attn_k, &ws.norm, None, &mut ws.k, t_ctx)?;
                ops::linear_q8_soa(rt, &layer.attn_v, &ws.norm, None, &mut ws.v, t_ctx)?;
            }
            ops::qk_norm_rope_neox_f32(
                rt,
                &mut ws.q,
                &mut ws.k,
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
                &ws.k,
                &ws.v,
                &mut self.k_cache[l],
                &mut self.v_cache[l],
                t_ctx,
                self.n_head_kv,
                self.head_dim,
                0,
                self.kv_cap,
            )?;
            if use_wmma_attn {
                ops::gqa_attention_prefill_wmma(
                    rt,
                    &ws.q,
                    &self.k_cache[l],
                    &self.v_cache[l],
                    &mut ws.attn,
                    ws.qg.as_mut().unwrap(),
                    ws.sc.as_mut().unwrap(),
                    ws.pr.as_mut().unwrap(),
                    ws.og.as_mut().unwrap(),
                    t_ctx,
                    self.n_head_q,
                    self.n_head_kv,
                    self.head_dim,
                    self.kv_cap,
                    scale,
                )?;
            } else {
                ops::gqa_attention_prefill_f16kv(
                    rt,
                    &ws.q,
                    &self.k_cache[l],
                    &self.v_cache[l],
                    &mut ws.attn,
                    t_ctx,
                    self.n_head_q,
                    self.n_head_kv,
                    0,
                    self.kv_cap,
                    scale,
                )?;
            }
            ops::linear_q8_soa(rt, &layer.attn_output, &ws.attn, None, &mut ws.proj, t_ctx)?;
            ops::add_f32(rt, &x, &ws.proj, &mut ws.res, t_ctx * hidden)?;
            std::mem::swap(&mut x, &mut ws.res);

            ops::rms_norm_f32(rt, &x, &layer.ffn_norm, &mut ws.norm, t_ctx, hidden, self.rms_eps)?;
            if use_f16_share {
                ops::cast_x_to_f16_scratch(rt, &ws.norm, t_ctx * hidden)?;
                ops::linear_q8_soa_from_f16_x(rt, &layer.ffn_gate, None, &mut ws.gate, t_ctx)?;
                ops::linear_q8_soa_from_f16_x(rt, &layer.ffn_up, None, &mut ws.up, t_ctx)?;
            } else {
                ops::linear_q8_soa(rt, &layer.ffn_gate, &ws.norm, None, &mut ws.gate, t_ctx)?;
                ops::linear_q8_soa(rt, &layer.ffn_up, &ws.norm, None, &mut ws.up, t_ctx)?;
            }
            ops::swiglu_f32(rt, &ws.gate, &ws.up, &mut ws.mid, t_ctx * inter)?;
            ops::linear_q8_soa(rt, &layer.ffn_down, &ws.mid, None, &mut ws.proj, t_ctx)?;
            ops::add_f32(rt, &x, &ws.proj, &mut ws.res, t_ctx * hidden)?;
            std::mem::swap(&mut x, &mut ws.res);
        }

        // Final norm on last token only -> fused hidden_bridge (F32) + q8_1 -> codec_head
        let last_off = (t_ctx - 1) * hidden;
        let last_in = x.slice(last_off..last_off + hidden);
        rt.stream.memcpy_dtod(&last_in, &mut self.d_x)?;
        ops::rms_norm_quantize_q8_1_with_f32_out(
            rt,
            &self.d_x,
            &self.output_norm,
            &mut self.hidden_bridge,
            1,
            hidden,
            self.rms_eps,
        )?;
        ops::gemv_q8_soa_from_q8_1(rt, &self.codec_head, None, &mut self.d_logits, 1)?;

        self.kv_len = t_ctx;
        Ok(())
    }

    pub fn prefill(
        &mut self,
        rt: &mut CudaRuntime,
        input_embed: &[f32],
        t_ctx: usize,
    ) -> Result<Vec<f32>> {
        self.prefill_device(rt, input_embed, t_ctx)?;
        Ok(rt.stream.clone_dtoh(&self.d_logits)?)
    }

    /// Upload per-utterance decode overlays and reset device counters (`d_pos`, `d_step`).
    pub fn prepare_decode_utterance(
        &mut self,
        rt: &CudaRuntime,
        trailing_text_hidden: &[f32],
        t_trailing: usize,
        tts_pad_embed: &[f32],
    ) -> Result<()> {
        let hidden = self.hidden_size;
        if t_trailing > self.trailing_cap_rows {
            let new_cap = t_trailing.next_power_of_two();
            self.d_trailing_text = unsafe { rt.stream.alloc::<f32>(new_cap * hidden)? };
            self.trailing_cap_rows = new_cap;
            self.decode_graph = None;
        }
        if t_trailing > 0 {
            let mut dst = self.d_trailing_text.slice_mut(0..t_trailing * hidden);
            rt.stream.memcpy_htod(trailing_text_hidden, &mut dst)?;
        }
        rt.stream.memcpy_htod(tts_pad_embed, &mut self.d_tts_pad)?;
        rt.stream.memcpy_htod(&[self.kv_len as i32], &mut self.d_pos)?;
        rt.stream.memcpy_htod(&[0i32], &mut self.d_step)?;
        rt.stream.memcpy_htod(&[t_trailing as i32], &mut self.d_t_trailing)?;
        Ok(())
    }

    /// Grow KV cache layer-by-layer (tiny peak overhead) when `kv_len >= kv_cap`.
    fn grow_kv_cache_if_needed(&mut self, rt: &CudaRuntime) -> Result<()> {
        if self.kv_len < self.kv_cap {
            return Ok(());
        }
        anyhow::ensure!(
            self.kv_len < self.max_seq_len,
            "KV cache full (kv_len={}, max_seq_len={})",
            self.kv_len,
            self.max_seq_len
        );
        let old_cap = self.kv_cap;
        let new_cap = (old_cap * 2).min(self.max_seq_len);
        let kv_elems = self.n_head_kv * new_cap * self.head_dim;
        for l in 0..self.num_layers {
            let mut new_k = rt.stream.alloc_zeros::<f16>(kv_elems)?;
            ops::kv_cache_realloc_copy_f16(
                rt,
                &self.k_cache[l],
                &mut new_k,
                self.n_head_kv,
                self.kv_len,
                self.head_dim,
                old_cap,
                new_cap,
            )?;
            self.k_cache[l] = new_k;

            let mut new_v = rt.stream.alloc_zeros::<f16>(kv_elems)?;
            ops::kv_cache_realloc_copy_f16(
                rt,
                &self.v_cache[l],
                &mut new_v,
                self.n_head_kv,
                self.kv_len,
                self.head_dim,
                old_cap,
                new_cap,
            )?;
            self.v_cache[l] = new_v;
        }
        self.kv_cap = new_cap;
        self.decode_graph = None;
        self.decode_graph_legacy = None;
        Ok(())
    }

    fn record_decode_layers(&mut self, rt: &mut CudaRuntime) -> Result<()> {
        let hidden = self.hidden_size;
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();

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
            if self.head_dim == 128 {
                ops::qk_norm_rope_table_kv_write_decode_f16(
                    rt,
                    &mut self.d_q,
                    &self.d_k,
                    &self.d_v,
                    &layer.attn_q_norm,
                    &layer.attn_k_norm,
                    &self.d_rope_cos,
                    &self.d_rope_sin,
                    &mut self.k_cache[l],
                    &mut self.v_cache[l],
                    self.n_head_q,
                    self.n_head_kv,
                    Some(&self.d_pos),
                    0,
                    self.kv_cap,
                    self.rms_eps,
                )?;
            } else {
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
                    self.kv_cap,
                    self.rope_theta,
                    self.rms_eps,
                )?;
            }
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
                self.kv_cap,
                scale,
            )?;
            ops::gemv_q8_soa_n1_add_from_q8_1(rt, &layer.attn_output, &mut self.d_x)?;

            ops::rms_norm_quantize_q8_1_into_scratch(rt, &self.d_x, &layer.ffn_norm, 1, hidden, self.rms_eps)?;
            ops::gemv_q8_soa_glu_q8_soa_n1_to_b(rt, &layer.ffn_gate, &layer.ffn_up)?;
            ops::gemv_q8_soa_n1_add_from_q8_1_b(rt, &layer.ffn_down, &mut self.d_x)?;
        }

        // Single-kernel RMSNorm -> hidden_bridge (F32) + q8_1 scratch -> codec_head
        ops::rms_norm_quantize_q8_1_with_f32_out(
            rt,
            &self.d_x,
            &self.output_norm,
            &mut self.hidden_bridge,
            1,
            hidden,
            self.rms_eps,
        )?;
        ops::gemv_q8_soa_from_q8_1(rt, &self.codec_head, None, &mut self.d_logits, 1)?;
        Ok(())
    }

    fn record_decode_step_async(
        &mut self,
        rt: &mut CudaRuntime,
        codes16_dev: &CudaSlice<i32>,
    ) -> Result<()> {
        let hidden = self.hidden_size;
        let qs_ptrs = self
            .d_embed_qs_ptrs
            .as_ref()
            .expect("register_cp_embeddings not called");
        let ds_ptrs = self
            .d_embed_ds_ptrs
            .as_ref()
            .expect("register_cp_embeddings not called");

        ops::compose_talker_embed_16_indexed(
            rt,
            qs_ptrs,
            ds_ptrs,
            codes16_dev,
            &self.d_trailing_text,
            &self.d_tts_pad,
            &self.d_step,
            &self.d_t_trailing,
            &mut self.d_x,
            hidden,
        )?;
        self.record_decode_layers(rt)?;
        ops::advance_decode_counters(rt, &mut self.d_pos, &mut self.d_step)?;
        Ok(())
    }

    /// Zero-H2D, zero-D2H asynchronous Talker decode step consuming `code_predictor.d_codes` on GPU.
    pub fn launch_decode_step_async(
        &mut self,
        rt: &mut CudaRuntime,
        codes16_dev: &CudaSlice<i32>,
        cp_codec_embds: &[Q8SoaMatrix],
    ) -> Result<()> {
        self.grow_kv_cache_if_needed(rt)?;
        if self.d_embed_qs_ptrs.is_none() {
            self.register_cp_embeddings(rt, cp_codec_embds)?;
        }
        let codes_ptr = {
            let (p, _g) = codes16_dev.device_ptr(&rt.stream);
            p
        };
        if self.decode_graph.is_none() || self.captured_codes_ptr != codes_ptr {
            let max_dim = self
                .intermediate_size
                .max(self.n_head_q * self.head_dim)
                .max(self.hidden_size);
            rt.ensure_q8_1_scratch(1, max_dim)?;
            rt.stream.begin_capture(
                cuda_sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )?;
            let res = self.record_decode_step_async(rt, codes16_dev);
            let graph = rt
                .stream
                .end_capture(cuda_sys::CUgraphInstantiate_flags(0))?;
            res?;
            if let Some(ref g) = graph {
                g.upload()?;
            }
            self.decode_graph = graph;
            self.captured_codes_ptr = codes_ptr;
        }
        self.decode_graph
            .as_ref()
            .expect("decode_graph captured")
            .launch()?;
        self.kv_len += 1;
        Ok(())
    }

    fn record_decode_step(&mut self, rt: &mut CudaRuntime) -> Result<()> {
        let hidden = self.hidden_size;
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
        self.record_decode_layers(rt)
    }

    pub fn decode_step(
        &mut self,
        rt: &mut CudaRuntime,
        prev_codes: &[i32],
        cp_codec_embds: &[Q8SoaMatrix],
        overlay_f32: &[f32],
    ) -> Result<Vec<f32>> {
        self.grow_kv_cache_if_needed(rt)?;
        if self.d_embed_qs_ptrs.is_none() {
            self.register_cp_embeddings(rt, cp_codec_embds)?;
        }

        let pos = self.kv_len;
        let seq_len = pos + 1;

        rt.stream.memcpy_htod(&[pos as i32], &mut self.d_pos)?;
        rt.stream.memcpy_htod(prev_codes, &mut self.d_prev_codes)?;
        rt.stream.memcpy_htod(overlay_f32, &mut self.d_overlay)?;

        if self.decode_graph_legacy.is_none() {
            let max_dim = self
                .intermediate_size
                .max(self.n_head_q * self.head_dim)
                .max(self.hidden_size);
            rt.ensure_q8_1_scratch(1, max_dim)?;
            rt.stream.begin_capture(
                cuda_sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )?;
            let res = self.record_decode_step(rt);
            let graph = rt
                .stream
                .end_capture(cuda_sys::CUgraphInstantiate_flags(0))?;
            res?;
            if let Some(ref g) = graph {
                g.upload()?;
            }
            self.decode_graph_legacy = graph;
        }

        self.decode_graph_legacy
            .as_ref()
            .expect("decode_graph_legacy captured")
            .launch()?;

        self.kv_len = seq_len;
        Ok(rt.stream.clone_dtoh(&self.d_logits)?)
    }

    pub fn read_hidden_bridge(&self, rt: &CudaRuntime) -> Result<Vec<f32>> {
        Ok(rt.stream.clone_dtoh(&self.hidden_bridge)?)
    }
}
