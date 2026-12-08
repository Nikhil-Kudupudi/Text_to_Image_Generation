{
const D = window.DATA;
const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const f = (x, n = 3) => Number(x).toFixed(n);
const RM = matchMedia('(prefers-reduced-motion: reduce)').matches;
const M = Object.fromEntries(D.m3.metrics.filter(r => r.config !== 'real').map(r => [r.config, r]));
const REAL = D.m3.metrics.filter(r => r.config === 'real');
const CFG = ['sd_baseline','sd_tuned','sd_tuned_clipskip2','sd_bert_adapter','sd_gpt2_adapter','ldm_bert','amused'];
const NICE = {sd_baseline:'SD baseline · PNDM 50', sd_tuned:'SD tuned · Euler-a 30', sd_tuned_clipskip2:'Tuned, CLIP penultimate', sd_bert_adapter:'Tuned + BERT adapter', sd_gpt2_adapter:'Tuned + GPT-2 adapter', ldm_bert:'LDM-BERT · 256 px', amused:'aMUSEd · 256 px'};
const GS = [1, 3, 5, 7.5, 11, 15];

// ---------- SD 1.5 noise schedule: scaled-linear betas, 1000 steps ----------
const ACP = (() => { const a = [], b0 = Math.sqrt(0.00085), b1 = Math.sqrt(0.012); let p = 1;
  for (let i = 0; i < 1000; i++) { const b = (b0 + (b1 - b0) * i / 999) ** 2; p *= 1 - b; a.push(p); } return a; })();
const leading = n => { const r = Math.floor(1000 / n); return Array.from({length: n}, (_, i) => (n - 1 - i) * r + 1); };
function rng(seed) { return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
  t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
function noiseCanvas(seed) { // 64x64, the latent's resolution
  const c = document.createElement('canvas'); c.width = c.height = 64; const x = c.getContext('2d'), im = x.createImageData(64, 64), r = rng(seed);
  for (let i = 0; i < im.data.length; i += 4) for (let k = 0; k < 3; k++) {
    const g = Math.sqrt(-2 * Math.log(r() + 1e-9)) * Math.cos(6.2832 * r()); im.data[i + k] = Math.max(0, Math.min(255, 128 + 62 * g)); }
  for (let i = 3; i < im.data.length; i += 4) im.data[i] = 255; x.putImageData(im, 0, 0); return c; }
const imgCache = {};
const loadImg = src => imgCache[src] ||= new Promise(res => { const i = new Image(); i.onload = () => res(i); i.onerror = () => res(null); i.src = src; });
function drawNoisy(ctx, img, noise, ab) { // x_t = sqrt(ab)·x0 + sqrt(1-ab)·eps, drawn as a blend (no pixel read-back)
  const W = ctx.canvas.width, s = Math.sqrt(ab), n = Math.sqrt(1 - ab);
  ctx.globalAlpha = 1; ctx.imageSmoothingEnabled = true; ctx.drawImage(noise, 0, 0, W, W);
  if (img) { ctx.globalAlpha = s / (s + n); ctx.drawImage(img, 0, 0, W, W); } ctx.globalAlpha = 1; }

// ---------- hero ----------
$('#heroStats').innerHTML = [
  ['4,700', 'generated images scored with FID, IS and CLIP'],
  [f(M.sd_baseline.FID, 1), 'best FID: SD 1.5 baseline, PNDM 50 steps'],
  [f(M.sd_tuned.CLIP_mean), 'best CLIP score: tuned, Euler-a 30 steps'],
  [Math.round((1 - M.sd_tuned.sec_per_image / M.sd_baseline.sec_per_image) * 100) + '%', `less time per image (${f(M.sd_tuned.sec_per_image,1)} s vs ${f(M.sd_baseline.sec_per_image,1)} s on a T4)`]
].map(([b, s]) => `<div class="card stat"><b class="num">${b}</b><span>${s}</span></div>`).join('');

// ---------- pipeline flow ----------
const words = c => c.replace(/([.,!?])/g, ' $1').split(/\s+/).filter(Boolean);
const STAGES = [
  {m: 'm1', t: 'COCO photo + caption', s: 'input'}, {m: 'm1', t: 'Clean & curate', s: 'milestone 1'},
  {m: 'm1', t: 'Tokenize', s: '77 slots'}, {m: 'm2', t: 'Text encoder', s: 'prompt_embeds'},
  {m: 'm2', t: 'Seeded noise', s: '4×64×64 latent'}, {m: 'm2', t: 'Denoise loop', s: 'UNet + CFG + sampler'},
  {m: 'm2', t: 'VAE decode', s: '→ 512×512'}, {m: 'm3', t: 'Score', s: 'FID · IS · CLIP'}];
$('#strip').innerHTML = STAGES.map((s, i) => `<button class="stage ${s.m}" data-i="${i}">${i + 1}. ${s.t}<small>${s.s}</small></button>`).join('');
$('#flowCap').innerHTML = D.gallery.map((g, i) => `<option value="${i}">${esc(g.caption)}</option>`).join('');
let flowI = 0, flowTimer = null, flowAnim = null;
function flowShow(i) {
  flowI = i; cancelAnimationFrame(flowAnim);
  document.querySelectorAll('.stage').forEach((b, k) => { b.classList.toggle('on', k === i); b.classList.toggle('done', k < i); });
  const g = D.gallery[$('#flowCap').value], pic = $('#flowPic'), info = $('#flowInfo'), w = words(g.caption), m = M.sd_tuned;
  const toks = ['&lt;|startoftext|&gt;', ...w.map(esc), '&lt;|endoftext|&gt;'];
  const H = [
    () => [`<img src="${g.real}" alt="Real COCO photo">`, `<h3>The raw pair</h3><p>A COCO val2017 photo and one of its ~5 human captions:</p><p class="lede">“${esc(g.caption)}”</p><p class="hint">This is caption #${g.idx} of the 500 held-out evaluation captions. Its photo never reached adapter training.</p>`],
    () => [`<img src="${g.real}" alt="Real COCO photo">`, `<h3>Clean, filter, resize</h3><p>Unicode/HTML repair, lowercase, normalise punctuation and whitespace; drop empty, &lt;3-word, &gt;60-word, missing-image and duplicate captions. Photos → RGB, centre-cropped to 512×512 to match SD 1.5's training size.</p><dl class="readout"><dt>captions in</dt><dd>25,014</dd><dt>altered by cleaning</dt><dd>22,248</dd><dt>after filters</dt><dd>24,784</dd><dt>curated pairs</dt><dd>6,000 (3,000 photos × 2)</dd></dl>`],
    () => [`<img src="${g.real}" alt="Real COCO photo">`, `<h3>Tokenize into 77 slots</h3><div class="tokens">${toks.map((t, k) => `<span class="tok ${k === 0 || k === toks.length - 1 ? 'sp' : ''}">${t}</span>`).join('')}<span class="tok pad">pad × ${77 - toks.length}</span></div><p class="hint">Word pieces shown at word level for readability; CLIP's BPE splits rarer words further. Our longest caption used 34 of 77 tokens, so nothing was ever truncated.</p>`],
    () => [`<img src="${g.real}" alt="Real COCO photo">`, `<h3>Encode: 77 × 768 numbers</h3><p>CLIP ViT-L/14's text Transformer turns every slot into 768 numbers: <b>59,136</b> numbers in all. We compute these ourselves and pass them as <span class="mono">prompt_embeds</span>, plus the empty-string embedding as the negative prompt. Ours matched the pipeline's own to a max difference of ${D.m2.sd15.integration.max_abs_embedding_difference.toFixed(3)} (fp32 vs fp16).</p><p><a href="#anatomy">See real stored embedding values →</a></p>`],
    () => { const c = document.createElement('canvas'); c.width = c.height = 300; c.getContext('2d').drawImage(noiseCanvas(g.seed), 0, 0, 300, 300);
      return [c, `<h3>Seeded starting noise</h3><p>A CPU random generator seeded with <b>42 + ${g.idx} = ${g.seed}</b> draws a 4×64×64 latent of pure Gaussian noise: 16,384 numbers, 48× fewer than the 786,432 pixel values of the final image. Every SD configuration starts from this same noise, so differences come from the setting, not luck.</p>`]; },
    () => { const c = document.createElement('canvas'); c.width = c.height = 300; const ctx = c.getContext("2d"), ts = leading(30);
      loadImg(g.images.sd_tuned).then(img => { let k = 0, last = 0; const tick = now => { if (now - last > 90) { last = now;
          drawNoisy(ctx, img, noiseCanvas(g.seed + k), ACP[ts[k]]); $('#flowK') && ($('#flowK').textContent = `step ${k + 1}/30 · t = ${ts[k]}`); k++; }
        if (k < 30) flowAnim = requestAnimationFrame(tick); else ctx.drawImage(img, 0, 0, 300, 300); }; flowAnim = requestAnimationFrame(tick); });
      return [c, `<h3>Denoise: 30 Euler-ancestral steps</h3><p class="num" id="flowK"></p><p>At each step the 860 M-parameter UNet predicts the noise twice (with the caption, and with the empty prompt), guidance at g = 7.5 combines them, and the sampler removes a slice of noise. Euler-ancestral also adds a little fresh noise each step.</p><p><a href="#denoise">Compare samplers step by step →</a></p>`]; },
    () => [`<img src="${g.images.sd_tuned}" alt="Generated image">`, `<h3>Decode back to pixels</h3><p>The VAE decoder expands the clean 4×64×64 latent into a 512×512×3 image. On the T4 the whole tuned run took <b>${f(m.sec_per_image, 2)} s</b> per image at batch 4, peak memory 2.63 GB.</p>`],
    () => [`<img src="${g.images.sd_tuned}" alt="Generated image">`, `<h3>Score it</h3><dl class="readout"><dt>CLIP score, this image</dt><dd>${f(g.clip.sd_tuned)}</dd><dt>CLIP score, tuned set mean</dt><dd>${f(m.CLIP_mean)}</dd><dt>CLIP score, real photos</dt><dd>${f(REAL[0].CLIP_mean)}</dd><dt>FID, tuned set (N = 500)</dt><dd>${f(m.FID, 1)}</dd><dt>IS, tuned set</dt><dd>${f(m.IS_mean, 1)} ± ${f(m.IS_std, 1)}</dd></dl><p class="hint">CLIP score is per image; FID and IS only exist for a whole set. <a href="#scores">All scores →</a></p>`]];
  const [p, html] = H[i](); pic.replaceChildren(); typeof p === 'string' ? pic.innerHTML = p : pic.append(p); info.innerHTML = html;
}
function flowStop() { clearInterval(flowTimer); flowTimer = null; $('#flowRun').textContent = '▶ Run the data flow'; }
$('#flowRun').onclick = () => { if (flowTimer) return flowStop(); $('#flowRun').textContent = '❚❚ Pause';
  if (flowI >= 7) flowI = -1; flowShow(++flowI);
  flowTimer = setInterval(() => { if (flowI >= 7) return flowStop(); flowShow(++flowI); }, RM ? 4000 : 3400); };
$('#strip').onclick = e => { const b = e.target.closest('.stage'); if (b) { flowStop(); flowShow(+b.dataset.i); } };
$('#flowCap').onchange = () => flowShow(flowI);
flowShow(0);

// ---------- milestone 1 ----------
const fs = D.m1.caption_filter_stages.stages, ss = D.m1.subset_summary;
const fun = [['COCO captions (5,000 photos)', fs[0].remaining], ['after empty/short/long/missing filters', fs[4].remaining], ['after dropping duplicates', fs[5].remaining], ['curated: 3,000 photos × 2 captions', ss.n_pairs]];
$('#funnel').innerHTML = fun.map(([l, v], i) => `<div class="bar ${i === 3 ? 'hi' : ''}"><span>${l}</span><div class="track"><div class="fill" style="width:${v / fun[0][1] * 100}%"></div></div><span class="v">${v.toLocaleString()}</span></div>`).join('');
const rt = D.m1.clip_retrieval_metrics, tk = D.m1.caption_token_stats;
$('#m1Stats').innerHTML = [
  [`${(rt.recall_at_1 * 100).toFixed(1)}%`, `CLIP retrieval R@1 (R@5 ${(rt.recall_at_5 * 100).toFixed(1)}%, R@10 ${(rt.recall_at_10 * 100).toFixed(1)}%)`],
  [`${Math.round(rt.times_better_than_chance)}×`, 'better than chance at picking the right photo'],
  [`${tk.mean.toFixed(1)} / 77`, `mean CLIP tokens per caption (max ${tk.max}, ${tk.n_truncated} truncated)`],
  [`${ss.caption_words.mean.toFixed(1)}`, `mean words per caption (range ${ss.caption_words.min}–${ss.caption_words.max})`],
  [f(D.m1.generation_runs.runs.reduce((a, r) => a + r.clip_text_generated, 0) / D.m1.generation_runs.runs.length), 'CLIP score of the 5 first test renders (PNDM 30 steps)'],
  ['seed 42', 'one seed for every sampling choice, so the subset is reproducible']
].map(([b, s]) => `<div class="card stat"><b class="num">${b}</b><span>${s}</span></div>`).join('');
const EH = D.m1.embedding_health, EUSE = {clip_text_joint: 'retrieval and CLIP scoring', clip_sd_pooled: "SD 1.5's own encoder, pooled", bert_cls: 'BERT comparison', bert_mean: 'BERT comparison'};
$('#embTable').innerHTML = `<thead><tr><th>File</th><th>Shape</th><th class="n">mean ‖v‖</th><th>All finite</th><th>Used for</th></tr></thead><tbody>` +
  Object.entries(EH).map(([k, v]) => `<tr><td class="mono">${k}.npy</td><td class="num">${v.shape.join(' × ')}</td><td class="n">${v.norm_mean.toFixed(2)}</td><td>${v.all_finite ? 'yes' : 'no'}</td><td>${EUSE[k] || ''}</td></tr>`).join('') + '</tbody>';

// ---------- anatomy ----------
const E = D.embeds, ENC = Object.keys(E.encoders);
const cw = words(E.captions[0]), toks = ['<|startoftext|>', ...cw, '<|endoftext|>'];
$('#tokens').innerHTML = toks.map((t, i) => `<span class="tok ${i === 0 || i === toks.length - 1 ? 'sp' : ''}">${esc(t)}</span>`).join('') + `<span class="tok pad">pad × ${77 - toks.length}</span>`;
$('#tokNote').textContent = `“${E.captions[0]}” → ${toks.length} slots used, ${77 - toks.length} padding. Start/end markers in red. CLIP: 77 slots × 768 numbers each.`;
let encSel = ENC[0];
const LESSON = {
  'CLIP SD pooled (ViT-L/14)': 'Siblings far closer than strangers. This is the encoder SD 1.5 was trained with, and the one we kept.',
  'CLIP joint (ViT-B/32)': 'Same story in the smaller CLIP we use as a judge: it separates scenes clearly.',
  'BERT mean': 'Sibling and stranger score almost the same: BERT knows grammar, not what a scene looks like.',
  'BERT [CLS]': 'The stranger even scores higher than the sibling. The [CLS] vector carries little scene meaning without fine-tuning.',
  'GPT-2 mean': 'Every caption sits at ≈ 0.999 to every other: next-word prediction leaves all sentences pointing the same way.'};
function drawEnc() {
  document.querySelectorAll('#encTabs button').forEach(b => b.classList.toggle('on', b.dataset.e === encSel));
  const e = E.encoders[encSel], mx = Math.max(...e.first.flat().map(Math.abs));
  $('#encTitle').textContent = `${encSel}: ${e.dim} numbers per caption`;
  const col = v => { const t = Math.min(1, Math.abs(v) / mx); return v < 0 ? `color-mix(in srgb,var(--pru) ${t * 100}%,var(--panel))` : `color-mix(in srgb,var(--car) ${t * 100}%,var(--panel))`; };
  $('#heat').innerHTML = e.first.map((row, k) => `<div class="hint" style="margin-top:6px">${['caption', 'sibling', 'unrelated'][k]}: “${esc(E.captions[k])}”</div><div class="heat" style="grid-template-columns:repeat(48,1fr)">${row.map(v => `<i style="background:${col(v)}" title="${v}"></i>`).join('')}</div>`).join('');
  $('#encNums').textContent = `[${e.first[0].slice(0, 8).map(v => v.toFixed(3)).join(', ')}, … ${e.dim - 8} more]`;
  $('#cosBars').innerHTML = [['caption ↔ sibling', e.sibling_cos], ['caption ↔ unrelated', e.random_cos], ['gap', e.sibling_cos - e.random_cos]].map(([l, v], i) =>
    `<div class="bar ${i === 2 ? 'hi' : i === 1 ? 'ref' : ''}"><span>${l}</span><div class="track"><div class="fill" style="width:${Math.max(0, v) * 100}%"></div></div><span class="v">${v.toFixed(3)}</span></div>`).join('');
  $('#encLesson').textContent = LESSON[encSel] || '';
}
$('#encTabs').innerHTML = ENC.map(k => `<button data-e="${esc(k)}">${esc(k)}</button>`).join('');
$('#encTabs').onclick = e => { const b = e.target.closest('button'); if (b) { encSel = b.dataset.e; drawEnc(); } };
drawEnc();
const gaps = {...Object.fromEntries(Object.entries(D.m1.encoder_sibling_scores).map(([k, v]) => [k, v.gap])),
  'GPT-2 mean': D.m2.encoders.scores['GPT-2 mean'].gap, 'GPT-2 last token': D.m2.encoders.scores['GPT-2 last token'].gap};
const gmax = Math.max(...Object.values(gaps));
$('#gapBars').innerHTML = Object.entries(gaps).sort((a, b) => b[1] - a[1]).map(([k, v], i) =>
  `<div class="bar ${i === 0 ? 'hi' : ''}"><span>${esc(k)}</span><div class="track"><div class="fill" style="width:${v / gmax * 100}%"></div></div><span class="v">${v.toFixed(3)}</span></div>`).join('');

// ---------- samplers: shared info ----------
const SAMP = [
  {k: 'pndm', n: 'PNDM', st: 50, line: 'Pseudo-numerical multistep: reuses its last few noise predictions to extrapolate each step. SD 1.5 ships with it; our baseline.'},
  {k: 'ddim', n: 'DDIM', st: 50, line: 'Deterministic at eta = 0: steps along the predicted clean image, so the same noise always gives the same picture.'},
  {k: 'lms', n: 'LMS', st: 30, line: 'Linear multistep: fits a polynomial through the last few slopes to take longer, smoother steps.'},
  {k: 'euler', n: 'Euler', st: 30, line: 'The simplest ODE solver: one straight step along the current slope per timestep.'},
  {k: 'euler_a', n: 'Euler-ancestral', st: 30, line: 'Euler plus fresh noise each step, so it never settles on one path; tends to add detail. Our tuned pick.', anc: true},
  {k: 'dpmpp', n: 'DPM-Solver++', st: 20, line: 'Second-order solver designed for diffusion: the best quality per step, in 20 steps.'},
  {k: 'unipc', n: 'UniPC', st: 20, line: 'Predictor-corrector solver in the same fast class as DPM-Solver++.'}];
const SR = Object.fromEntries(D.m2.samplers.map(r => [r.sampler, r]));
SAMP.forEach(s => { const r = SR[s.k]; s.label = r.label; s.clip = +r.clip_score_mean; s.spi = +r.seconds / 10; s.imgs = D.m2_images[r.label]; });
const P2 = D.m2.sd15.prompts;

// ---------- denoising simulator ----------
let sim = {s: SAMP[4], p: 0, k: 0, timer: null, img: null, noise: null};
const sctx = $('#simCanvas').getContext('2d');
$('#simSamplers').innerHTML = SAMP.map((s, i) => `<button data-i="${i}">${s.n} · ${s.st}</button>`).join('');
$('#simPrompt').innerHTML = P2.slice(0, 4).map((p, i) => `<option value="${i}">${esc(p)}</option>`).join('');
async function simLoad() {
  simPause(); sim.k = 0; sim.img = await loadImg(sim.s.imgs[sim.p]); sim.noise = noiseCanvas(42);
  document.querySelectorAll('#simSamplers button').forEach((b, i) => b.classList.toggle('on', SAMP[i] === sim.s));
  $('#simName').textContent = `${sim.s.n}, ${sim.s.st} steps`; $('#simLine').textContent = sim.s.line;
  const ts = leading(sim.s.st); $('#simTicks').innerHTML = ts.map(t => `<i style="left:${t / 10}%"></i>`).join('') + '<i class="cur" id="tcur"></i>';
  simDraw();
}
function simDraw() {
  const ts = leading(sim.s.st), N = ts.length, done = sim.k >= N, t = done ? 0 : ts[sim.k], ab = done ? 1 : ACP[t];
  if (sim.s.anc && sim.k > 0 && !done) sim.noise = noiseCanvas(42 + sim.k * 7);
  if (done) { sctx.globalAlpha = 1; sim.img && sctx.drawImage(sim.img, 0, 0, 512, 512); } else drawNoisy(sctx, sim.img, sim.noise, ab);
  const s = Math.sqrt(ab), n = Math.sqrt(1 - ab);
  $('#mSig').style.width = s / (s + n) * 100 + '%'; $('#mNoi').style.width = n / (s + n) * 100 + '%';
  $('#tcur').style.left = t / 10 + '%';
  $('#simRead').innerHTML = `<dt>step</dt><dd>${Math.min(sim.k + 1, N)} / ${N}${done ? ' · done' : ''}</dd><dt>timestep t</dt><dd>${t}</dd><dt>ᾱ<sub>t</sub> (signal kept)</dt><dd>${ab.toFixed(4)}</dd>
    <dt>UNet calls so far</dt><dd>${2 * Math.min(sim.k + 1, N)} (2 per step for CFG)</dd><dt>T4 clock</dt><dd>${(sim.s.spi * Math.min(sim.k + 1, N) / N).toFixed(1)} of ${sim.s.spi.toFixed(1)} s</dd>
    <dt>CLIP score (10 prompts)</dt><dd>${done ? f(sim.s.clip, 4) : '…'}</dd>`;
  $('#simFormula').textContent = `x_t = ${s.toFixed(3)} · x̂₀ + ${n.toFixed(3)} · ε`;
}
function simPause() { clearInterval(sim.timer); sim.timer = null; $('#simPlay').textContent = '▶ Play'; }
$('#simPlay').onclick = () => { if (sim.timer) return simPause(); if (sim.k >= sim.s.st) sim.k = 0; $('#simPlay').textContent = '❚❚ Pause';
  sim.timer = setInterval(() => { simDraw(); sim.k++; if (sim.k > sim.s.st) simPause(); }, Math.max(60, sim.s.spi * 1000 / sim.s.st / 2.2)); };
$('#simStep').onclick = () => { simPause(); if (sim.k < sim.s.st) { sim.k++; simDraw(); } };
$('#simReset').onclick = () => { simPause(); sim.k = 0; simDraw(); };
$('#simSamplers').onclick = e => { const b = e.target.closest('button'); if (b) { sim.s = SAMP[+b.dataset.i]; simLoad(); } };
$('#simPrompt').onchange = () => { sim.p = +$('#simPrompt').value; simLoad(); };
let raceAnim = null;
$('#simRace').onclick = async () => {
  cancelAnimationFrame(raceAnim); const p = sim.p, box = $('#race');
  box.innerHTML = SAMP.map((s, i) => `<figure style="margin:0"><div class="pic"><canvas width="200" height="200" id="rc${i}"></canvas></div><figcaption><b>${s.n}</b> · ${s.st} steps<br><span class="num" id="rt${i}">0.0 s</span></figcaption></figure>`).join('');
  const imgs = await Promise.all(SAMP.map(s => loadImg(s.imgs[p]))), nz = noiseCanvas(42), speed = 2.5, t0 = performance.now();
  const frame = now => { const el = (now - t0) / 1000 * speed; let live = false;
    SAMP.forEach((s, i) => { const ts = leading(s.st), k = Math.floor(el / s.spi * s.st), ctx = $('#rc' + i).getContext('2d');
      if (k < s.st) { live = true; drawNoisy(ctx, imgs[i], s.anc ? noiseCanvas(42 + k * 7) : nz, ACP[ts[k]]); $('#rt' + i).textContent = `${Math.min(el, s.spi).toFixed(1)} s · step ${k + 1}`; }
      else if (!ctx.done) { ctx.done = true; ctx.drawImage(imgs[i], 0, 0, 200, 200); $('#rt' + i).textContent = `done in ${s.spi.toFixed(1)} s · CLIP ${f(s.clip)}`; } });
    if (live) raceAnim = requestAnimationFrame(frame); };
  raceAnim = requestAnimationFrame(frame); box.scrollIntoView({block: 'nearest', behavior: RM ? 'auto' : 'smooth'});
};
simLoad();

// ---------- sampler cards + images ----------
const cmax = Math.max(...SAMP.map(s => s.clip)), tmax = Math.max(...SAMP.map(s => s.spi));
let cardSel = 4;
const imgRow = (title, arr, caps) => `<h3 style="font-size:16px;margin-top:10px">${title}</h3><div class="imgrow">${arr.map((src, i) => `<figure style="margin:0"><img src="${src}" alt="${esc(caps[i])}" loading="lazy"><figcaption>${esc(caps[i])}</figcaption></figure>`).join('')}</div>`;
function drawCards() {
  $('#sampCards').innerHTML = SAMP.map((s, i) => `<button class="samp ${i === cardSel ? 'on' : ''}" data-i="${i}"><b>${s.n}</b> · ${s.st} steps<p>${s.line}</p>
    <div class="bar" style="grid-template-columns:44px 1fr 52px"><span>CLIP</span><div class="track"><div class="fill" style="width:${(s.clip - .29) / (cmax - .29) * 100}%"></div></div><span class="v">${f(s.clip)}</span></div>
    <div class="bar ref" style="grid-template-columns:44px 1fr 52px"><span>s/img</span><div class="track"><div class="fill" style="width:${s.spi / tmax * 100}%"></div></div><span class="v">${s.spi.toFixed(1)}</span></div></button>`).join('');
  const s = SAMP[cardSel];
  $('#sampImgs').innerHTML = imgRow(`${s.n}, ${s.st} steps · CLIP ${f(s.clip)}`, s.imgs, P2) + (cardSel ? imgRow(`PNDM baseline, 50 steps · CLIP ${f(SAMP[0].clip)}`, SAMP[0].imgs, P2) : '');
}
$('#sampCards').onclick = e => { const b = e.target.closest('.samp'); if (b) { cardSel = +b.dataset.i; drawCards(); } };
drawCards();

// ---------- schedule heat table + spacing chart ----------
const SCH = Object.fromEntries(D.m2.schedule.map(r => [r.label, +r.clip_score_mean]));
const COLS = [['plain', '', ''], ['+ Karras', '', '_karras'], ['+ zero-SNR', '_zerosnr', ''], ['+ both', '_zerosnr', '_karras']];
let schSel = 'dpmpp_s20_g7.5_trailing';
function drawSched() {
  const heat = v => `color-mix(in srgb,${v > .3 ? 'var(--ok)' : 'var(--car)'} ${Math.min(60, Math.abs(v - .3) * 600)}%,transparent)`;
  $('#schedTable').innerHTML = `<thead><tr><th>spacing</th>${COLS.map(c => `<th class="n">${c[0]}</th>`).join('')}</tr></thead><tbody>` +
    ['leading', 'trailing', 'linspace'].map(sp => `<tr><th>${sp}</th>${COLS.map(([, z, k]) => { const l = `dpmpp_s20_g7.5_${sp}${z}${k}`;
      return `<td data-l="${l}" class="${l === schSel ? 'sel' : ''}" style="background:${heat(SCH[l])}" tabindex="0">${f(SCH[l])}</td>`; }).join('')}</tr>`).join('') + '</tbody>';
  $('#schedImgs').innerHTML = imgRow(`${schSel.replace('dpmpp_s20_g7.5_', '').replace(/_/g, ' + ')} · CLIP ${f(SCH[schSel])}`, D.m2_images[schSel], P2);
}
$('#schedTable').onclick = e => { const c = e.target.closest('td[data-l]'); if (c) { schSel = c.dataset.l; drawSched(); } };
$('#schedTable').onkeydown = e => { if (e.key === 'Enter') e.target.click(); };
drawSched();
const SPACING = {leading: leading(20), trailing: Array.from({length: 20}, (_, i) => Math.round(1000 - i * 50) - 1),
  linspace: Array.from({length: 20}, (_, i) => Math.round(999 - i * 999 / 19))};
function svgFit(svg, fn) { const ro = new ResizeObserver(() => fn(svg.clientWidth, svg.clientHeight)); ro.observe(svg); return () => fn(svg.clientWidth, svg.clientHeight); }
svgFit($('#spacingSvg'), (W, H) => { const L = 74, R = 12, x = t => L + (W - L - R) * t / 1000;
  $('#spacingSvg').innerHTML = Object.entries(SPACING).map(([k, ts], r) => { const y = 24 + r * 38;
    return `<text x="0" y="${y + 4}" font-size="13">${k}</text><line x1="${L}" x2="${W - R}" y1="${y}" y2="${y}" stroke="var(--line)"/>` + ts.map(t => `<circle cx="${x(t)}" cy="${y}" r="3.5" fill="${t >= 999 ? 'var(--car)' : 'var(--pru)'}"/>`).join('') +
      `<text x="${W - R}" y="${y - 8}" font-size="11.5" text-anchor="end" fill="var(--mute)">starts at t = ${ts[0]}</text>`; }).join('') +
    `<text x="${L}" y="${H - 4}" font-size="11.5" fill="var(--mute)">t = 0</text><text x="${W - R}" y="${H - 4}" font-size="11.5" text-anchor="end" fill="var(--mute)">1000</text>`; });

// ---------- guidance ----------
let gI = 3, gCap = 0;
const GT = {1: 'No guidance: the UNet runs once per step (half the time) and the caption barely steers. Subjects come out malformed or missing.',
  3: 'Lowest FID of the sweep: realistic and still varied. The composition is already fixed by the noise from here on.',
  5: 'Peak CLIP score: the best caption adherence.', 7.5: "SD's default and our setting; ties g = 5 on average rank.",
  11: 'Colours saturate and images start to look alike, so FID climbs while alignment stays flat.', 15: 'Heaviest guidance (with rescale 0.7): highest FID among g ≥ 3, no gain in alignment.'};
$('#gCaps').innerHTML = D.gallery.map((g, i) => `<button data-i="${i}">${esc(g.caption)}</button>`).join('');
const gDraw = svgFit($('#gSvg'), (W, H) => {
  const rows = GS.map(g => M['sweep_g' + g]), L = 40, R = 44, T = 14, B = 26, x = i => L + (W - L - R) * i / 5;
  const fy = v => T + (H - T - B) * (1 - (v - 125) / 35), cy = v => T + (H - T - B) * (1 - (v - .26) / .065);
  const line = (fn, key) => rows.map((r, i) => `${i ? 'L' : 'M'}${x(i)},${fn(+r[key])}`).join('');
  $('#gSvg').innerHTML = `<path d="${line(fy, 'FID')}" stroke="var(--car)" stroke-width="2.5" fill="none"/><path d="${line(cy, 'CLIP_mean')}" stroke="var(--pru)" stroke-width="2.5" fill="none"/>` +
    rows.map((r, i) => `<circle cx="${x(i)}" cy="${fy(+r.FID)}" r="${i === gI ? 6 : 3.5}" fill="var(--car)"/><circle cx="${x(i)}" cy="${cy(+r.CLIP_mean)}" r="${i === gI ? 6 : 3.5}" fill="var(--pru)"/><text x="${x(i)}" y="${H - 6}" font-size="12" text-anchor="middle">${GS[i]}</text>`).join('') +
    `<line x1="${x(gI)}" x2="${x(gI)}" y1="${T}" y2="${H - B}" stroke="var(--mute)" stroke-dasharray="3 3"/>` +
    `<text x="4" y="${T + 4}" font-size="12" fill="var(--car)">FID ↓</text><text x="${W - 4}" y="${T + 4}" font-size="12" text-anchor="end" fill="var(--pru)">CLIP ↑</text>`; });
function drawG() {
  const g = GS[gI], r = M['sweep_g' + g], it = D.gallery[gCap];
  $('#gVal').textContent = g; $('#gSlide').value = gI;
  document.querySelectorAll('#gCaps button').forEach((b, i) => b.classList.toggle('on', i === gCap));
  $('#gImgs').innerHTML = `<figure style="margin:0"><img src="${it.images['sweep_g' + g]}" alt="Generated at g ${g}"><figcaption>g = ${g} · this image's CLIP ${f(it.clip['sweep_g' + g])}</figcaption></figure><figure style="margin:0"><img src="${it.real}" alt="Real COCO photo"><figcaption>real COCO photo</figcaption></figure>`;
  $('#gRead').innerHTML = `<dt>FID (N = 200)</dt><dd>${f(r.FID, 1)}</dd><dt>Inception Score</dt><dd>${f(r.IS_mean, 2)} ± ${f(r.IS_std, 2)}</dd><dt>CLIP score</dt><dd>${f(r.CLIP_mean)}</dd><dt>seconds / image</dt><dd>${f(r.sec_per_image, 2)}</dd><dt>real photos (CLIP / IS)</dt><dd>${f(REAL[1].CLIP_mean)} / ${f(REAL[1].IS_mean, 1)}</dd>`;
  $('#gText').textContent = GT[g]; gDraw();
}
$('#gSlide').oninput = () => { gI = +$('#gSlide').value; drawG(); };
$('#gCaps').onclick = e => { const b = e.target.closest('button'); if (b) { gCap = +b.dataset.i; drawG(); } };
drawG();

// ---------- adapter training loop ----------
const ND = {cap: [20, 20, 'Caption batch', '4 pairs, 10% → empty'], enc: [20, 105, 'BERT', 'frozen', 1], ad: [20, 190, 'Adapter', '15.4 M trainable'],
  base: [20, 275, '+ empty-prompt CLIP', '→ 77 × 768 grid', 1], img: [250, 20, 'COCO photo', '512 × 512'], vae: [250, 105, 'VAE encoder', 'frozen → 4×64×64', 1],
  noi: [250, 190, '+ noise ε at random t', 'z_t = √ᾱ z₀ + √(1−ᾱ) ε'], unet: [460, 190, 'UNet 860 M', 'frozen · predicts ε̂', 1], loss: [460, 290, 'Loss', 'MSE(ε̂, ε) + 0.1·cos']};
const ED = [['cap', 'enc'], ['enc', 'ad'], ['ad', 'base'], ['img', 'vae'], ['vae', 'noi'], ['noi', 'unet'], ['base', 'unet'], ['unet', 'loss']];
const cxy = k => { const [x, y] = ND[k]; return [x + 80, y + 30]; };
const path = (a, b) => { const [x1, y1] = cxy(a), [x2, y2] = cxy(b); return `M${x1},${y1} C${(x1 + x2) / 2},${y1} ${(x1 + x2) / 2},${y2} ${x2},${y2}`; };
$('#loopSvg').innerHTML = ED.map(([a, b]) => `<path id="e_${a}_${b}" d="${path(a, b)}"/>`).join('') + `<path id="back" d="M460,325 C330,372 215,372 192,300 C186,270 184,240 180,220"/>` +
  Object.entries(ND).map(([k, [x, y, t, s, fz]]) => `<g class="nd ${fz ? 'frozen' : ''}" id="n_${k}"><rect x="${x}" y="${y}" width="160" height="60" rx="10"/><text x="${x + 12}" y="${y + 25}">${t}</text><text class="s" x="${x + 12}" y="${y + 45}">${s}</text></g>`).join('');
const PH = [
  [['cap', 'img'], [], 'Sample a batch', 'Four caption–photo pairs from 5,000 training pairs (both captions of 2,500 photos; the 500 evaluation photos are excluded). One caption in ten is swapped for the empty prompt so guidance still works later.'],
  [['enc'], ['cap_enc'], 'Encode the text', 'Frozen BERT (or GPT-2) turns each token into a 768-number state. It was never trained to describe images.'],
  [['ad', 'base'], ['enc_ad', 'ad_base'], 'Adapter maps into CLIP space', 'Linear layer → two pre-norm Transformer layers (8 heads) → linear output, added to the empty-prompt CLIP grid. Output: 77 × 768, the shape SD expects.'],
  [['vae', 'noi'], ['img_vae', 'vae_noi'], 'Noise the photo', 'The frozen VAE compresses the photo to a 4×64×64 latent; Gaussian noise ε is mixed in at a random timestep t.'],
  [['unet'], ['noi_unet', 'base_unet'], 'Predict the noise', "The frozen UNet sees the noisy latent and the adapter's grid through cross-attention and predicts the noise ε̂."],
  [['loss'], ['unet_loss'], 'Measure the error', "Loss = MSE between predicted and true noise, plus 0.1 × (1 − cosine) pulling the adapter's mean token toward CLIP's pooled vector."],
  [['ad'], ['back'], 'Backpropagate into the adapter only', 'Gradients flow back through the frozen UNet into the adapter. AdamW, learning rate 1e-4, 100 warm-up steps.']];
let enc = 'bert', trainTimer = null;
const AD = () => D.m3[enc + '_adapter'];
function trainRead(step) { const a = AD();
  $('#trainRead').innerHTML = `<dt>step</dt><dd>${step.toLocaleString()} / ${a.steps.toLocaleString()}</dd><dt>batch × steps</dt><dd>${a.batch_size} × ${a.steps.toLocaleString()} ≈ ${(a.batch_size * a.steps / a.train_captions).toFixed(1)} epochs</dd>
  <dt>learning rate</dt><dd>${a.lr}</dd><dt>trainable parameters</dt><dd>${(a.trainable_params / 1e6).toFixed(1)} M</dd><dt>train time</dt><dd>${a.train_minutes} min on a ${a.gpu}</dd>`; $('#trainStep').textContent = step ? `step ${step.toLocaleString()}` : ''; }
function phase(i) { document.querySelectorAll('.loop .nd, .loop path').forEach(n => n.classList.remove('lit', 'back'));
  const [n, e, t, x] = PH[i], bk = i === 6; n.forEach(k => $('#n_' + k).classList.add(bk ? 'back' : 'lit')); e.forEach(k => $(k === 'back' ? '#back' : '#e_' + k).classList.add(bk ? 'back' : 'lit'));
  $('#loopTitle').textContent = t; $('#loopText').textContent = x; }
function gauge(pctShown) { const a = AD(), r = a.val_loss_reference, e0 = r['empty prompt'], c0 = r["CLIP (SD's own encoder)"];
  const pct = (e0 - a.val_loss_final) / (e0 - c0), other = D.m3[(enc === 'bert' ? 'gpt2' : 'bert') + '_adapter'], po = (e0 - other.val_loss_final) / (e0 - c0);
  $('#gauge').innerHTML = `<div class="ax"></div>` + [[0, `empty prompt ${e0.toFixed(6)}`], [1, `CLIP ${c0.toFixed(6)}`]].map(([p, l]) => `<div class="mk" style="left:${p * 100}%;top:40px;color:var(--mute)">${l}</div>`).join('') +
    `<div class="mk" style="left:${(pctShown ? pct : 0) * 100}%"><b>${enc === 'bert' ? 'BERT' : 'GPT-2'}</b><i></i></div>` + (pctShown ? `<div class="mk" style="left:${po * 100}%;opacity:.45">${enc === 'bert' ? 'GPT-2' : 'BERT'}<i></i></div>` : '');
  $('#gaugeText').textContent = pctShown ? `${enc === 'bert' ? 'BERT' : 'GPT-2'} adapter: ${a.val_loss_final.toFixed(6)}, closing ${Math.round(pct * 100)}% of the gap between "no caption" and CLIP. The ranking in loss matches the ranking in CLIP score (BERT 0.276, GPT-2 0.228). Tiny absolute differences: most of the noise is predictable without any caption.` : 'At step 0 the adapter outputs exactly the empty prompt, so it starts at the left end. Run the loop to train it.'; }
function trainStop() { clearTimeout(trainTimer); trainTimer = null; $('#trainPlay').textContent = '▶ Run training loop'; }
$('#trainPlay').onclick = () => { if (trainTimer) return trainStop(); $('#trainPlay').textContent = '❚❚ Pause'; let i = 0, step = 0, slow = 0; gauge(false);
  const tick = () => { phase(i); if (i === 6) { step = slow < 1 ? 1 : Math.min(3000, slow * 250); slow++; trainRead(step); }
    i = (i + 1) % 7; if (step >= 3000 && i === 0) { trainStop(); gauge(true); $('#loopTitle').textContent = 'Trained: 3,000 steps'; return; }
    trainTimer = setTimeout(tick, slow < 1 ? 1500 : 160); }; // first cycle slow to read, then fast-forward
  tick(); };
document.querySelectorAll('[data-enc]').forEach(b => b.onclick = () => { trainStop(); enc = b.dataset.enc; document.querySelectorAll('[data-enc]').forEach(x => x.classList.toggle('on', x === b));
  $('#n_enc text').textContent = enc === 'bert' ? 'BERT' : 'GPT-2'; $('#adSamples').src = `assets/plots/m3_${enc}_adapter_samples.jpg`; trainRead(0); gauge(false); });
$('#adSamples').src = 'assets/plots/m3_bert_adapter_samples.jpg'; trainRead(0); gauge(false);

// ---------- scores ----------
const MET = {FID: ['FID', 1, true], IS_mean: ['IS', 2, false], CLIP_mean: ['CLIP', 3, false], sec_per_image: ['s / image', 2, true]};
let met = 'FID';
$('#metricTabs').innerHTML = Object.entries(MET).map(([k, [n, , lo]]) => `<button data-m="${k}">${n} ${lo ? '↓' : '↑'}</button>`).join('');
function drawBars() { const [, dp, lo] = MET[met], rows = CFG.map(c => [NICE[c], +M[c][met], c]);
  if (REAL[0][met]) rows.push(['real COCO photos', +REAL[0][met], 'real']);
  const vals = rows.filter(r => r[2] !== 'real').map(r => r[1]), best = lo ? Math.min(...vals) : Math.max(...vals), mx = Math.max(...rows.map(r => r[1]));
  document.querySelectorAll('#metricTabs button').forEach(b => b.classList.toggle('on', b.dataset.m === met));
  $('#metricBars').innerHTML = rows.map(([l, v, c]) => `<div class="bar ${c === 'real' ? 'ref' : v === best ? 'hi' : ''}"><span>${l}</span><div class="track"><div class="fill" style="width:${v / mx * 100}%"></div></div><span class="v">${v.toFixed(dp)}</span></div>`).join(''); }
$('#metricTabs').onclick = e => { const b = e.target.closest('button'); if (b) { met = b.dataset.m; drawBars(); } };
drawBars();
let scat = 'models';
$('#scatTabs').innerHTML = `<button data-s="models">7 configurations (N = 500)</button><button data-s="guidance">guidance sweep (N = 200)</button>`;
const scatDraw = svgFit($('#scatSvg'), (W, H) => {
  const keys = scat === 'models' ? CFG : GS.map(g => 'sweep_g' + g), pts = keys.map(k => M[k]), small = W < 420;
  const xs = pts.map(p => +p.CLIP_mean), ys = pts.map(p => +p.FID), L = 44, R = 16, T = 16, B = 34;
  const x0 = Math.min(...xs) - .01, x1 = Math.max(...xs, REAL[0].CLIP_mean) + .01, y0 = Math.min(...ys) - 5, y1 = Math.max(...ys) + 5;
  const X = v => L + (W - L - R) * (v - x0) / (x1 - x0), Y = v => T + (H - T - B) * (v - y0) / (y1 - y0), rc = REAL[scat === 'models' ? 0 : 1].CLIP_mean;
  $('#scatSvg').innerHTML = `<line x1="${X(rc)}" x2="${X(rc)}" y1="${T}" y2="${H - B}" stroke="var(--mute)" stroke-dasharray="4 4"/><text x="${X(rc) + 4}" y="${T + 10}" font-size="11.5" fill="var(--mute)">real photos</text>` +
    `<text x="${L}" y="${H - 6}" font-size="12" fill="var(--mute)">CLIP ${x0.toFixed(2)}</text><text x="${W - R}" y="${H - 6}" font-size="12" text-anchor="end" fill="var(--mute)">${x1.toFixed(2)} →</text>` +
    `<text x="4" y="${T + 8}" font-size="12" fill="var(--mute)">FID ${Math.round(y0)}</text><text x="4" y="${H - B}" font-size="12" fill="var(--mute)">${Math.round(y1)}</text>` +
    (() => { const placed = []; // labels go left of their point; nudge down past any label already placed nearby
      return pts.map((p, i) => ({p, i, cx: X(xs[i]), cy: Y(ys[i])})).sort((a, b) => a.cy - b.cy).map(({p, i, cx, cy}) => {
        const r = 3 + Math.sqrt(+p.sec_per_image) * 3.4, lab = scat === 'models' ? (small ? p.label.replace('SD tuned ', '') : NICE[keys[i]]) : 'g = ' + GS[i];
        const w = lab.length * 6.6, right = cx - r - 8 - w < 0, x1 = right ? cx + r + 6 : cx - r - 6 - w; let ly = cy + 4;
        while (placed.some(q => Math.abs(q.y - ly) < 15 && x1 < q.x + q.w && q.x < x1 + w)) ly += 15;
        placed.push({x: x1, y: ly, w});
        return `<circle cx="${cx}" cy="${cy}" r="${r}" fill="color-mix(in srgb,${keys[i] === 'sd_tuned' || keys[i] === 'sweep_g7.5' ? 'var(--car)' : 'var(--pru)'} 55%,transparent)" stroke="var(--ink)" stroke-width=".6"/>` +
          (ly !== cy + 4 ? `<line x1="${cx}" y1="${cy}" x2="${right ? x1 - 2 : x1 + w + 2}" y2="${ly - 4}" stroke="var(--mute)" stroke-width=".8"/>` : '') +
          `<text x="${right ? x1 : x1 + w}" y="${ly}" font-size="12" text-anchor="${right ? 'start' : 'end'}">${esc(lab)}</text>`; }).join(''); })();
  document.querySelectorAll('#scatTabs button').forEach(b => b.classList.toggle('on', b.dataset.s === scat)); });
$('#scatTabs').onclick = e => { const b = e.target.closest('button'); if (b) { scat = b.dataset.s; scatDraw(); } };
$('#histSel').innerHTML = [...CFG, ...GS.map(g => 'sweep_g' + g)].map(c => `<option value="${c}">${esc(NICE[c] || M[c].label)}</option>`).join('');
const histDraw = svgFit($('#histSvg'), (W, H) => {
  const c = $('#histSel').value, bins = v => { const b = Array(30).fill(0); v.forEach(x => b[Math.max(0, Math.min(29, Math.floor((x - .15) / .01)))]++); return b.map(n => n / v.length); };
  const a = bins(D.clip_dist[c]), r = bins(D.clip_dist.real), mx = Math.max(...a, ...r), L = 8, B = 24, bw = (W - 2 * L) / 30, Y = v => (H - B) - (H - B - 10) * v / mx;
  $('#histSvg').innerHTML = a.map((v, i) => `<rect x="${L + i * bw + 1}" y="${Y(v)}" width="${bw - 2}" height="${H - B - Y(v)}" fill="var(--pru)" opacity=".75"/>`).join('') +
    `<path d="${r.map((v, i) => `${i ? 'L' : 'M'}${L + i * bw},${Y(v)} L${L + (i + 1) * bw},${Y(v)}`).join(' ')}" stroke="var(--mute)" stroke-width="2" fill="none"/>` +
    [.15, .25, .35, .45].map(t => `<text x="${L + (t - .15) / .01 * bw}" y="${H - 6}" font-size="12" text-anchor="middle" fill="var(--mute)">${t}</text>`).join('') +
    `<text x="${W - 8}" y="16" font-size="12.5" text-anchor="end">mean ${f(M[c].CLIP_mean)} · n = ${D.clip_dist[c].length}</text>`; });
$('#histSel').onchange = histDraw;
const RK = D.m3.ranking.filter(r => r.question === 'models');
$('#rankTable').innerHTML = `<thead><tr><th class="n">#</th><th>Configuration</th><th class="n">FID ↓</th><th class="n">IS ↑</th><th class="n">CLIP ↑</th><th class="n">s / img ↓</th><th class="n">avg rank</th></tr></thead><tbody>` +
  RK.map(r => `<tr class="${r.overall_rank === '2' ? 'best' : ''}"><td class="n">${r.overall_rank}</td><td>${esc(NICE[r.config])}${r.overall_rank === '2' ? ' · <b>final pick</b>' : ''}</td><td class="n">${f(r.FID, 1)}</td><td class="n">${f(r.IS_mean, 2)}</td><td class="n">${f(r.CLIP_mean)}</td><td class="n">${f(r.sec_per_image, 2)}</td><td class="n">${f(r.avg_rank, 2)}</td></tr>`).join('') + '</tbody>';
let galI = 0;
$('#galCaps').innerHTML = D.gallery.map((g, i) => `<button data-i="${i}">${esc(g.caption)}</button>`).join('');
function drawGal() { const g = D.gallery[galI], best = CFG.reduce((a, c) => g.clip[c] > g.clip[a] ? c : a, CFG[0]);
  document.querySelectorAll('#galCaps button').forEach((b, i) => b.classList.toggle('on', i === galI));
  $('#gal').innerHTML = `<figure><img src="${g.real}" alt="Real COCO photo"><figcaption><b>real photo</b></figcaption></figure>` +
    CFG.map(c => `<figure class="${c === best ? 'top' : ''}"><img src="${g.images[c]}" alt="${esc(NICE[c])}" loading="lazy"><figcaption>${esc(NICE[c])}<br><span class="num">CLIP ${f(g.clip[c])}</span>${c === best ? ' · best' : ''}</figcaption></figure>`).join(''); }
$('#galCaps').onclick = e => { const b = e.target.closest('button'); if (b) { galI = +b.dataset.i; drawGal(); } };
drawGal();

// ---------- decisions ----------
const DEC = [
  ['Compute prompt_embeds ourselves', "Exposes the conditioning interface, so any encoder can plug into SD's UNet.", `Verified against prompt=: max difference ${D.m2.sd15.integration.max_abs_embedding_difference.toFixed(3)} (fp32 encoder vs fp16 pipeline).`, 'Same code path the adapters used in milestone 3.'],
  ['No weight training in milestone 2', 'The brief says "implement or fine-tune"; tuning means turning knobs at inference time.', `The whole 22-config sweep cost ${D.m2.sd15.total_gpu_minutes} GPU-minutes.`, 'Fits a free Kaggle T4 with 30 GPU-hours a week.'],
  ['Pre-generated latents + CPU generator', 'A fixed seed is not enough: ancestral samplers draw extra noise and samplers consume the RNG differently; CUDA and CPU RNGs differ.', 'No cost.', 'Identical noise on any machine; tuned vs g = 7.5 renders gave identical CLIP scores on 200 shared captions.'],
  ['CLIP score for the sweep, FID only at the end', 'FID needs many images to mean anything.', '5,000 images ≈ 3.3 h per config with DPM-Solver++, so FID ran on 500 / 200.', 'FID compared only within equal-N blocks.'],
  ['DDPM and Heun out of the sweep', 'DDPM needs ~1,000 steps; Heun at 30 steps is 60 model calls, redundant with Euler.', '212 s vs 4.4 s per image: 48× the compute.', 'DDPM kept as a 2-prompt illustration.'],
  ['Zero-SNR rejected, Karras optional', 'Zero-terminal-SNR assumes a v-prediction model.', 'SD 1.5 predicts ε: zero-SNR gave saturated or black (NaN) images, CLIP 0.209.', 'Karras accepted by LMS, Euler, DPM++, UniPC; zero-SNR by DDIM, Euler, Euler-a, DPM++, UniPC.'],
  ['Left out PixArt-α, SDXL, SD 3, Flux', 'PixArt changes encoder and backbone at once (confounded); SDXL is still CLIP-family.', 'T5-XXL ≈ 9 GB; SD 3 / Flux 18.8 GB+ in fp16 and gated.', 'Would not fit the T4 budget or the one-variable design.'],
  ['aMUSEd as the transformer-only arm', 'Same CLIP ViT-L/14 as SD, so only the generator changes: masked tokens instead of noise.', '12 parallel steps, 1.6 s per image, but a 256 px model.', 'No starting noise, so it shares prompts and seeds, not latents.'],
  ['Resize everything to 256 px before FID / IS', 'LDM-BERT and aMUSEd render at 256 px; resolution should not decide the comparison.', 'Loses fine detail of the 512 px SD images.', 'Real photos resized the same way.'],
  ['Judge with CLIP ViT-B/32', 'Our models are conditioned on ViT-L/14; a different CLIP keeps the judge out of the contest.', 'Same model family, so it can still reward a wrong composition.', 'Raw cosine, not the 100× / 2.5× rescaled CLIPScore.'],
  ['Adapter trained through the denoising loss', 'Milestone 2 planned pure distillation to CLIP; milestone 3 trained through the frozen UNet so the adapter learns what the UNet uses.', '54 min (BERT) and 59 min (GPT-2) on a T4; 15.4 M parameters.', 'Zero-init output = empty prompt at step 0; 10% caption drop keeps guidance working.'],
  ['One self-contained notebook per job', "Kaggle's 30 GPU-hours/week and session limits; independent notebooks run in parallel sessions.", '≈ 7.7 Kaggle GPU-hours in total; evaluation of 4,700 images took 2.0 min locally.', 'Memory was never the limit: SD 1.5 peaked at 2.63 GB.']];
$('#decs').innerHTML = DEC.map(([t, w, c, k]) => `<div class="card"><h3>${t}</h3><dl><dt>Why</dt><dd>${w}</dd><dt>Cost / complexity</dt><dd>${c}</dd><dt>Compatibility</dt><dd>${k}</dd></dl></div>`).join('');

// ---------- compute (Table II of the final report) ----------
const CT = [['M1: curation + text encoding', 'RTX 5060 laptop, local', '15.9 s (CLIP)'], ['M2: sampler sweep, 22 configs', 'Tesla T4, Kaggle', '23.2 min'],
  ['M2: encoder comparison', 'Tesla T4, Kaggle', '57 s'], ['M2: SD / aMUSEd / LDM-BERT', 'Tesla T4, Kaggle', '67 s'], ['M3: render 5 models × 500', 'Tesla T4, Kaggle', '170.0 min'],
  ['M3: guidance sweep 6 × 200', 'Tesla T4, Kaggle', '75.2 min'], ['M3: BERT adapter train + render', 'Tesla T4, Kaggle', '53.9 + 37.1 min'],
  ['M3: GPT-2 adapter train + render', 'Tesla T4, Kaggle', '58.6 + 40.7 min'], ['M3: evaluation, 4,700 images', 'RTX 5060 laptop, local', '2.0 min']];
$('#computeTable').innerHTML = `<thead><tr><th>Stage</th><th>Hardware</th><th class="n">Logged time</th></tr></thead><tbody>${CT.map(r => `<tr><td>${r[0]}</td><td>${r[1]}</td><td class="n">${r[2]}</td></tr>`).join('')}</tbody>`;

// ---------- nav highlight ----------
const links = [...document.querySelectorAll('#nav a')];
const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) links.forEach(a => a.classList.toggle('on', a.getAttribute('href') === '#' + e.target.id)); }), {rootMargin: '-40% 0px -55% 0px'});
document.querySelectorAll('section[id]').forEach(s => io.observe(s));
}
