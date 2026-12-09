/**
 * app.js — Interactive UI Controller for CLIP & SigLIP 3D Explorer
 * References: arXiv:2103.00020 (CLIP) & arXiv:2303.15343 (SigLIP)
 */

(function () {
  const {
    PAIRS,
    getCanvas,
    embedTextPrompt,
    createCustomImageEntry,
    createCustomTextPair,
    updatePairCaption,
    computeBatchMetrics,
    evaluateZeroShot,
    sigmoid
  } = window.VLDataset;

  const STAGES = [
    {
      id: 0,
      short: '0. Batch Input',
      title: 'Step 0 · Image–Text Pair Batch (N pairs)',
      desc: 'Contrastive vision–language pre-training starts with a batch of N paired images and natural language captions (e.g., 400M WebImageText in CLIP, WebLI in SigLIP). Matching pairs share index i = j.',
      eq: 'Batch = { (I₁, T₁), (I₂, T₂), …, (I_N, T_N) }   |   N positive pairs, N² − N negative pairs'
    },
    {
      id: 1,
      short: '1. Dual Encoders',
      title: 'Step 1 · Parallel Vision Tower f_img(I) & Text Tower f_txt(T)',
      desc: 'An Image Encoder (ViT or ResNet) extracts visual representations while a Causal Transformer Text Encoder processes tokenized captions up to [EOS]. Both encoders run in parallel with no cross-attention bottleneck.',
      eq: 'h_img = f_img(Iᵢ) ∈ ℝ^{d_v}   |   h_txt = f_txt(Tⱼ) ∈ ℝ^{d_t}'
    },
    {
      id: 2,
      short: '2. L2 Projection',
      title: 'Step 2 · Linear Multimodal Projection & L2 Normalization',
      desc: 'Both towers linearly project into a shared d-dimensional multimodal space and L2-normalize onto the unit hypersphere. Dot products now equal exact cosine similarities ⟨uᵢ, vⱼ⟩ ∈ [−1, 1].',
      eq: 'uᵢ = norm(W_I · h_img) ,   vⱼ = norm(W_T · h_txt)   ⇒   cos(θᵢⱼ) = ⟨uᵢ, vⱼ⟩'
    },
    {
      id: 3,
      short: '3. N×N Matrix',
      title: 'Step 3 · Scaled Pairwise Similarity Logits (N × N)',
      desc: 'Computing all pairwise cosine similarities yields an N×N matrix scaled by learnable temperature t = exp(t\'). Green diagonal cells (i = j) are true image–caption pairs; off-diagonals are mismatched pairs. Click any 3D bar!',
      eq: 'CLIP Logits: zᵢⱼ = t · ⟨uᵢ, vⱼ⟩   |   SigLIP Logits: zᵢⱼ = t · ⟨uᵢ, vⱼ⟩ + b'
    },
    {
      id: 4,
      short: '4. Loss Objective',
      title: 'Step 4 · CLIP Global Softmax vs. SigLIP Pairwise Sigmoid',
      desc: 'CLIP normalizes rows and columns via global Softmax, requiring a full cross-device all-gather. SigLIP evaluates independent binary logistic loss on each pair with b ≈ −10, enabling memory-efficient chunked computation.',
      eq: 'CLIP: ½(CE_row + CE_col) [Global All-Gather]   vs.   SigLIP: −(1/N)∑∑ log σ(yᵢⱼ(t⟨uᵢ,vⱼ⟩ + b)) [Chunked]'
    },
    {
      id: 5,
      short: '5. Zero-Shot',
      title: 'Step 5 · Zero-Shot Image Classification via Text Prompts',
      desc: 'At inference, class labels become natural language prompts ("a photo of a {class}"). The image embedding uᵢ is scored against all K prompt embeddings vₖ—achieving ImageNet classification without task-specific fine-tuning!',
      eq: 'P(class k | I) = softmax_k( t · ⟨u, v_prompt(k)⟩ )   [or σ(t⟨u, vₖ⟩ + b) in SigLIP]'
    }
  ];

  const QUIZ = [
    {
      q: '1. In CLIP (arXiv:2103.00020), how are zero-shot image classifiers constructed without training a linear classification head?',
      opts: [
        'By clustering raw RGB pixels with k-means',
        'By embedding natural language class prompts (e.g. "a photo of a {label}") through the text encoder and taking cosine similarity',
        'By running an autoregressive decoder to caption every pixel',
        'By freezing ImageNet-1k labels inside the Vision Transformer'
      ],
      ans: 1,
      exp: 'CLIP converts candidate class names into text prompts (often ensembling 80 templates) and matches image embeddings to prompt embeddings via cosine similarity.'
    },
    {
      q: '2. What key architectural bottleneck in CLIP\'s Softmax contrastive loss does SigLIP (arXiv:2303.15343) eliminate?',
      opts: [
        'The Vision Transformer patch embedding layer',
        'L2 normalization of embeddings',
        'The global cross-device denominator sum required for row/column Softmax normalization',
        'The text tokenizer [EOS] token'
      ],
      ans: 2,
      exp: 'Softmax normalization couples every pair in the batch via a global denominator, requiring expensive all-gathers; SigLIP evaluates each pair independently with binary sigmoid loss.'
    },
    {
      q: '3. Why does SigLIP initialize its learnable bias parameter to b = −10 (with temperature t ≈ 10)?',
      opts: [
        'To force all image embeddings to zero',
        'Because each batch has 1 positive match and (N−1) negatives, preventing massive early gradient spikes from negative imbalance',
        'To double the learning rate of the Vision tower',
        'To convert cosine similarity into Euclidean distance'
      ],
      ans: 1,
      exp: 'With N−1 negatives per positive, starting near b = −10 aligns initial sigmoid predictions with the heavy negative prior and stabilizes training.'
    },
    {
      q: '4. According to SigLIP\'s batch-size scaling experiments, around what batch size does Sigmoid loss peak?',
      opts: [
        'Batch size 64',
        'Batch size 32,768 (32k), with diminishing returns at 1M',
        'Batch size 1,048,576 (1M) exclusively',
        'Batch size 1'
      ],
      ans: 1,
      exp: 'SigLIP peaks efficiently around batch size 32k (and also handles smaller batches like 512–4k stably), avoiding diminishing returns past 32k.'
    },
    {
      q: '5. What zero-shot ImageNet top-1 accuracy did SigLiT (SigLIP + Locked-Image Tuning) achieve using just 4 TPUv4 chips for 2 days?',
      opts: [
        '59.6%',
        '68.3%',
        '76.2%',
        '84.5%'
      ],
      ans: 3,
      exp: 'Freezing a strong pre-trained vision backbone (LiT) with SigLIP sigmoid loss reached 84.5% ImageNet zero-shot accuracy in 2 days on 4 TPUv4 chips.'
    }
  ];

  const state = {
    pairs: [...PAIRS],
    activeBatchIndices: [0, 1, 2, 3, 4, 5],
    selectedImg: 0,
    selectedTxt: 0,
    stage: 3,
    lossMode: 'siglip',
    temperature: 12,
    bias: -10,
    customPrompts: [],
    tourTimer: null,
    metrics: null,
    zeroShot: [],
    quizAnswers: {}
  };

  const canvas3d = document.getElementById('clip-3d-canvas');
  const engine = new window.CLIP3DEngine(canvas3d, {
    onSelectPair: (imgIdx, txtIdx) => {
      state.selectedImg = imgIdx;
      state.selectedTxt = txtIdx;
      recompute();
    },
    onAutoRotateChange: (val) => {
      const btn = document.getElementById('btn-autorotate');
      btn.textContent = `Auto-Orbit: ${val ? 'On' : 'Off'}`;
      btn.classList.toggle('active', val);
    }
  });

  function getBatchPairs() {
    return state.activeBatchIndices.map((idx) => state.pairs[idx]);
  }

  function recompute() {
    const batchPairs = getBatchPairs();
    const canvases = batchPairs.map((p) => getCanvas(p.id));
    state.metrics = computeBatchMetrics(batchPairs, {
      temperature: state.temperature,
      bias: state.bias
    });

    const activePair = batchPairs[state.selectedImg] || batchPairs[0];
    const promptList = [...new Set([...state.customPrompts, ...activePair.zeroShotLabels])].slice(0, 6);
    state.zeroShot = evaluateZeroShot(activePair.vec, promptList, {
      temperature: state.temperature,
      bias: state.bias
    });

    engine.setData({
      batchPairs,
      canvases,
      metrics: state.metrics,
      zeroShot: state.zeroShot,
      lossMode: state.lossMode,
      selectedImg: state.selectedImg,
      selectedTxt: state.selectedTxt
    });

    updateBadge();
    updateInspector();
    updateZeroShotPanel();
  }

  function renderPairBar() {
    const bar = document.getElementById('pair-bar');
    bar.innerHTML = '';
    const batchPairs = getBatchPairs();
    batchPairs.forEach((p, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'pair-chip' + (idx === state.selectedImg ? ' active' : '');
      const thumb = document.createElement('canvas');
      thumb.width = 48;
      thumb.height = 48;
      thumb.getContext('2d').drawImage(getCanvas(p.id), 0, 0, 48, 48);

      const meta = document.createElement('div');
      meta.innerHTML = `<span class="pair-chip-title">Pair ${idx + 1}: ${p.title}</span><span class="pair-chip-sub">"${p.shortCaption}"</span>`;
      btn.appendChild(thumb);
      btn.appendChild(meta);
      btn.addEventListener('click', () => {
        state.selectedImg = idx;
        state.selectedTxt = idx;
        renderPairBar();
        recompute();
      });
      bar.appendChild(btn);
    });
  }

  function updateBadge() {
    const modeLabel = state.lossMode === 'clip' ? 'CLIP (Softmax)' : 'SigLIP (Sigmoid)';
    const isMatch = state.selectedImg === state.selectedTxt;
    document.getElementById('badge-mode').textContent = modeLabel;
    document.getElementById('badge-pair').textContent = `(I${state.selectedImg + 1}, T${state.selectedTxt + 1}) ${isMatch ? 'Match' : 'Mismatch'}`;
  }

  function updateInspector() {
    const batchPairs = getBatchPairs();
    const imgPair = batchPairs[state.selectedImg];
    const txtPair = batchPairs[state.selectedTxt];
    const i = state.selectedImg;
    const j = state.selectedTxt;
    const isMatch = i === j;

    const badge = document.getElementById('insp-match-badge');
    badge.textContent = isMatch ? 'Positive Pair (y = +1)' : 'Negative Pair (y = −1)';
    badge.classList.toggle('neg', !isMatch);

    const preview = document.getElementById('insp-img-preview');
    preview.getContext('2d').drawImage(getCanvas(imgPair.id), 0, 0, preview.width, preview.height);

    document.getElementById('insp-title').textContent = `I${i + 1} (${imgPair.title}) × T${j + 1}`;
    document.getElementById('insp-caption').textContent = `"${txtPair.caption}"`;

    const cos = state.metrics.cosine[i][j];
    const clipP = state.metrics.i2tProbs[i][j];
    const sigP = state.metrics.sigProbs[i][j];
    const sigL = state.metrics.sigLosses[i][j];

    document.getElementById('insp-chips').innerHTML = `
      <span class="m-chip">cos: <strong>${cos.toFixed(3)}</strong></span>
      <span class="m-chip">CLIP p: <strong>${(clipP * 100).toFixed(1)}%</strong></span>
      <span class="m-chip">SigLIP σ: <strong>${(sigP * 100).toFixed(1)}%</strong></span>
      <span class="m-chip">Pair Loss: <strong>${sigL.toFixed(3)}</strong></span>
    `;

    const tokensEl = document.getElementById('insp-tokens');
    if (tokensEl) {
      tokensEl.innerHTML = (txtPair.tokens || [])
        .map((tok) => {
          const isSpecial = tok === '[SOS]' || tok === '[EOS]';
          return `<span class="tok-chip${isSpecial ? ' special' : ''}">${tok}</span>`;
        })
        .join('');
    }

    const updateBtn = document.getElementById('btn-update-caption');
    if (updateBtn) {
      updateBtn.textContent = `↻ Update Active T${j + 1}`;
    }

    drawMatrixHeatmap();
    drawLossCurve(cos, isMatch);
    renderPairBar();
  }

  function drawMatrixHeatmap() {
    const canvas = document.getElementById('matrix-canvas');
    const ctx = canvas.getContext('2d');
    const N = state.metrics.n;
    const cell = canvas.width / N;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) {
        const val = state.lossMode === 'clip'
          ? state.metrics.i2tProbs[r][c]
          : state.metrics.sigProbs[r][c];
        const isDiag = r === c;
        const isSel = r === state.selectedImg && c === state.selectedTxt;

        const intensity = Math.min(1, Math.max(0.08, val));
        ctx.fillStyle = isDiag
          ? `rgba(52, 211, 153, ${0.25 + intensity * 0.75})`
          : state.lossMode === 'clip'
            ? `rgba(56, 189, 248, ${0.12 + intensity * 0.75})`
            : `rgba(168, 85, 247, ${0.12 + intensity * 0.75})`;
        ctx.fillRect(c * cell + 1, r * cell + 1, cell - 2, cell - 2);

        if (isSel) {
          ctx.strokeStyle = '#facc15';
          ctx.lineWidth = 2.2;
          ctx.strokeRect(c * cell + 1.5, r * cell + 1.5, cell - 3, cell - 3);
        }
      }
    }

    document.getElementById('matrix-stats').innerHTML = `
      <div><strong>Batch Loss:</strong><br/>
        CLIP Sym CE: <code>${state.metrics.clipLoss.toFixed(3)}</code><br/>
        SigLIP Loss: <code>${state.metrics.siglipLoss.toFixed(3)}</code>
      </div>
      <div><strong>Comm Pattern:</strong><br/>
        ${state.lossMode === 'clip' ? state.metrics.clipCommOps : state.metrics.siglipCommOps}
      </div>
    `;
  }

  function drawLossCurve(activeCos, isMatch) {
    const canvas = document.getElementById('loss-curve-canvas');
    const ctx = canvas.getContext('2d');
    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    // Axes
    const padL = 32, padR = 14, padT = 14, padB = 22;
    const pw = W - padL - padR;
    const ph = H - padT - padB;

    ctx.strokeStyle = 'rgba(148,163,184,0.22)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, padT);
    ctx.lineTo(padL, H - padB);
    ctx.lineTo(W - padR, H - padB);
    ctx.stroke();

    // Sigmoid curve across cos in [-0.2, 1.0]
    ctx.beginPath();
    for (let k = 0; k <= 80; k++) {
      const cos = -0.2 + (k / 80) * 1.2;
      const logit = state.temperature * cos + (state.lossMode === 'siglip' ? state.bias : 0);
      const yVal = sigmoid(logit);
      const x = padL + (k / 80) * pw;
      const y = H - padB - yVal * ph;
      if (k === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = state.lossMode === 'siglip' ? '#34d399' : '#38bdf8';
    ctx.lineWidth = 2.4;
    ctx.stroke();

    // Active dot
    const clamped = Math.max(-0.2, Math.min(1.0, activeCos));
    const ax = padL + ((clamped + 0.2) / 1.2) * pw;
    const aLogit = state.temperature * activeCos + (state.lossMode === 'siglip' ? state.bias : 0);
    const ay = H - padB - sigmoid(aLogit) * ph;

    ctx.fillStyle = isMatch ? '#facc15' : '#fb7185';
    ctx.beginPath();
    ctx.arc(ax, ay, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.4;
    ctx.stroke();

    ctx.fillStyle = '#94a3b8';
    ctx.font = '10px Inter, sans-serif';
    ctx.fillText('cos = -0.2', padL, H - 6);
    ctx.fillText('cos = 1.0', W - 54, H - 6);
    ctx.fillText('σ=1', 4, padT + 6);
    ctx.fillText(`t=${state.temperature}, b=${state.lossMode === 'siglip' ? state.bias : 0}`, padL + 8, padT + 10);
  }

  function updateZeroShotPanel() {
    const container = document.getElementById('zs-bars');
    container.innerHTML = '';
    const batchPairs = getBatchPairs();
    const activePair = batchPairs[state.selectedImg];

    state.zeroShot.forEach((item, idx) => {
      const prob = state.lossMode === 'clip' ? item.clipProb : item.sigProb;
      const pct = (prob * 100).toFixed(1);
      const row = document.createElement('div');
      row.className = 'pred-item';
      row.innerHTML = `
        <div class="pred-head">
          <span>${idx === 0 ? '★ ' : ''}${item.prompt}</span>
          <strong>${pct}% (cos ${item.cosine.toFixed(2)})</strong>
        </div>
        <div class="pred-track">
          <div class="pred-fill" style="width:${Math.max(3, prob * 100)}%"></div>
        </div>
      `;
      container.appendChild(row);
    });

    document.getElementById('zs-mode-tag').textContent =
      state.lossMode === 'clip' ? 'Softmax over Prompts' : 'Independent Sigmoid';
    document.getElementById('zs-insight').textContent =
      `Image I${state.selectedImg + 1} (${activePair.title}) is compared directly against ${state.zeroShot.length} natural-language prompts in joint embedding space—zero task-specific classifier training required.`;
  }

  /* ---------------------------------------------------------------
     Walkthrough Steps & Controls
     --------------------------------------------------------------- */
  function renderStageControls() {
    const pills = document.getElementById('step-pills');
    pills.innerHTML = '';
    STAGES.forEach((s) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'step-pill' + (s.id === state.stage ? ' active' : '');
      btn.textContent = s.short;
      btn.addEventListener('click', () => setStage(s.id));
      pills.appendChild(btn);
    });

    const active = STAGES[state.stage];
    document.getElementById('stage-detail-box').innerHTML = `
      <h4>${active.title}</h4>
      <p>${active.desc}</p>
      <div class="eq-strip">${active.eq}</div>
    `;
  }

  function setStage(idx) {
    state.stage = (idx + STAGES.length) % STAGES.length;
    engine.setStage(state.stage);
    renderStageControls();
  }

  document.getElementById('btn-prev-step').addEventListener('click', () => setStage(state.stage - 1));
  document.getElementById('btn-next-step').addEventListener('click', () => setStage(state.stage + 1));
  document.getElementById('btn-play-tour').addEventListener('click', () => {
    const btn = document.getElementById('btn-play-tour');
    if (state.tourTimer) {
      clearInterval(state.tourTimer);
      state.tourTimer = null;
      btn.textContent = '▶ Auto Tour';
    } else {
      btn.textContent = '❚❚ Pause Tour';
      state.tourTimer = setInterval(() => setStage(state.stage + 1), 3400);
    }
  });

  // Camera presets
  document.querySelectorAll('.cam-pills .pill[data-cam]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.cam-pills .pill[data-cam]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      engine.setCameraPreset(btn.dataset.cam);
    });
  });

  document.getElementById('btn-autorotate').addEventListener('click', (e) => {
    const next = !engine.autoRotate;
    engine.setAutoRotate(next);
    e.target.textContent = `Auto-Orbit: ${next ? 'On' : 'Off'}`;
    e.target.classList.toggle('active', next);
  });

  // Loss Mode Toggle
  function setLossMode(mode) {
    state.lossMode = mode;
    document.getElementById('btn-mode-clip').classList.toggle('active', mode === 'clip');
    document.getElementById('btn-mode-siglip').classList.toggle('active', mode === 'siglip');
    document.getElementById('bias-control').style.opacity = mode === 'siglip' ? '1' : '0.45';
    recompute();
  }
  document.getElementById('btn-mode-clip').addEventListener('click', () => setLossMode('clip'));
  document.getElementById('btn-mode-siglip').addEventListener('click', () => setLossMode('siglip'));

  // Sliders
  document.getElementById('slider-temp').addEventListener('input', (e) => {
    state.temperature = Number(e.target.value);
    document.getElementById('val-temp').textContent = state.temperature;
    recompute();
  });
  document.getElementById('slider-bias').addEventListener('input', (e) => {
    state.bias = Number(e.target.value);
    document.getElementById('val-bias').textContent = state.bias;
    recompute();
  });

  // Matrix Canvas Click
  document.getElementById('matrix-canvas').addEventListener('click', (e) => {
    const rect = e.target.getBoundingClientRect();
    const N = state.metrics.n;
    const c = Math.min(N - 1, Math.max(0, Math.floor(((e.clientX - rect.left) / rect.width) * N)));
    const r = Math.min(N - 1, Math.max(0, Math.floor(((e.clientY - rect.top) / rect.height) * N)));
    state.selectedImg = r;
    state.selectedTxt = c;
    recompute();
  });

  // Custom Text Input & Pair Generator Workbench
  function setCustomStatus(msg) {
    const el = document.getElementById('custom-text-status');
    if (el) el.textContent = msg;
  }

  document.getElementById('custom-text-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const input = document.getElementById('custom-text-input');
    const txt = input.value.trim();
    if (!txt) return;

    const entry = createCustomTextPair(txt);
    state.pairs.unshift(entry);
    state.activeBatchIndices = [0, 1, 2, 3, 4, 5];
    state.selectedImg = 0;
    state.selectedTxt = 0;
    state.customPrompts.unshift(txt);
    state.customPrompts = state.customPrompts.slice(0, 3);
    renderPairBar();
    recompute();
    setCustomStatus(`Generated 3D Pair I₁/T₁ for "${txt}" (${entry.tokens.length} tokens)`);
  });

  document.getElementById('btn-update-caption').addEventListener('click', () => {
    const input = document.getElementById('custom-text-input');
    const txt = input.value.trim();
    if (!txt) {
      input.focus();
      setCustomStatus('Enter text above first to update the selected Text Tower caption.');
      return;
    }
    const targetIdx = state.activeBatchIndices[state.selectedTxt];
    const targetPair = state.pairs[targetIdx];
    updatePairCaption(targetPair, txt);
    renderPairBar();
    recompute();
    setCustomStatus(`Updated T${state.selectedTxt + 1} caption to "${txt}" — N×N matrix & loss recomputed!`);
  });

  document.getElementById('btn-add-prompt').addEventListener('click', () => {
    const input = document.getElementById('custom-text-input');
    const txt = input.value.trim();
    if (!txt) {
      input.focus();
      setCustomStatus('Enter text above first to add a Zero-Shot candidate prompt.');
      return;
    }
    state.customPrompts.unshift(txt);
    state.customPrompts = state.customPrompts.slice(0, 4);
    recompute();
    setCustomStatus(`Added zero-shot prompt "${txt}" to Stage 5 classifier.`);
  });

  document.querySelectorAll('.quick-chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      const input = document.getElementById('custom-text-input');
      input.value = chip.dataset.text || '';
      input.focus();
      setCustomStatus(`Filled "${input.value}" — click Generate 3D Pair, Update Active T, or + Zero-Shot Prompt.`);
    });
  });

  // Custom Image Upload
  document.getElementById('upload-input').addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const img = new Image();
    img.onload = () => {
      const entry = createCustomImageEntry(img, file.name);
      state.pairs.unshift(entry);
      // Replace slot 0 in active batch with uploaded image
      state.activeBatchIndices = [0, 1, 2, 3, 4, 5];
      state.selectedImg = 0;
      state.selectedTxt = 0;
      renderPairBar();
      recompute();
    };
    img.src = URL.createObjectURL(file);
  });

  /* ---------------------------------------------------------------
     Comparison Lab (CLIP Softmax vs SigLIP Sigmoid Scaling)
     --------------------------------------------------------------- */
  function renderComparisonLab() {
    const N = Number(document.getElementById('sim-batch-size').value);
    const D = Number(document.getElementById('sim-devices').value);

    const perDeviceLocal = Math.round(N / D);
    const clipMatrixElements = (N * N).toExponential(2);
    const sigChunkElements = Math.round((N * N) / D).toExponential(2);

    const qualityNote =
      N <= 4096
        ? 'Struggles: too few negatives per softmax denominator'
        : N === 32768
          ? 'Optimal CLIP training batch (32,768 in paper)'
          : 'High memory pressure from global N×N softmax matrix';

    const sigQualityNote =
      N <= 4096
        ? 'Stable! Sigmoid handles 512–4k batches much better'
        : N === 32768
          ? 'Optimal Peak! SigLIP reaches peak efficiency at 32k'
          : 'Diminishing returns past 32k; still chunk-memory safe';

    document.getElementById('compare-clip-card').innerHTML = `
      <h3>CLIP · Symmetric Softmax (arXiv:2103.00020)</h3>
      <p class="insp-sub">Global row &amp; column normalization couples all ${N.toLocaleString()} pairs across all ${D} chips.</p>
      <div class="eq-box">L = −½ ∑ᵢ [ log(exp(t·sᵢᵢ)/∑ₖ exp(t·sᵢₖ)) + col ]</div>
      <div class="compare-kv">
        <div class="kv-box">
          <div class="kv-label">Cross-Device Sync</div>
          <div class="kv-val" style="color:#fb7185;">Global All-Gather</div>
        </div>
        <div class="kv-box">
          <div class="kv-label">Full Matrix Elements</div>
          <div class="kv-val">${clipMatrixElements}</div>
        </div>
        <div class="kv-box">
          <div class="kv-label">Bias Parameter</div>
          <div class="kv-val">None (shift-invariant)</div>
        </div>
        <div class="kv-box">
          <div class="kv-label">Batch Behavior</div>
          <div class="kv-val" style="font-size:0.82rem;">${qualityNote}</div>
        </div>
      </div>
    `;

    document.getElementById('compare-siglip-card').innerHTML = `
      <h3>SigLIP · Pairwise Sigmoid (arXiv:2303.15343)</h3>
      <p class="insp-sub">Independent binary classification per pair; chunks ${perDeviceLocal.toLocaleString()}×${perDeviceLocal.toLocaleString()} blocks per chip.</p>
      <div class="eq-box">L = −(1/N) ∑ᵢ ∑ⱼ log σ( yᵢⱼ · (t·sᵢⱼ + b) ), &nbsp; b_init = −10</div>
      <div class="compare-kv">
        <div class="kv-box">
          <div class="kv-label">Cross-Device Sync</div>
          <div class="kv-val" style="color:#34d399;">Chunked Ring (No Softmax)</div>
        </div>
        <div class="kv-box">
          <div class="kv-label">Per-Chunk Elements</div>
          <div class="kv-val" style="color:#34d399;">${sigChunkElements} (÷${D})</div>
        </div>
        <div class="kv-box">
          <div class="kv-label">Bias Parameter</div>
          <div class="kv-val">b = −10 (Negative Prior)</div>
        </div>
        <div class="kv-box">
          <div class="kv-label">Batch Behavior</div>
          <div class="kv-val" style="font-size:0.82rem;">${sigQualityNote}</div>
        </div>
      </div>
    `;
  }

  document.getElementById('sim-batch-size').addEventListener('change', renderComparisonLab);
  document.getElementById('sim-devices').addEventListener('change', renderComparisonLab);

  /* ---------------------------------------------------------------
     Quiz
     --------------------------------------------------------------- */
  function renderQuiz() {
    const container = document.getElementById('quiz-container');
    container.innerHTML = '';
    QUIZ.forEach((item, qi) => {
      const card = document.createElement('div');
      card.className = 'quiz-card';
      const chosen = state.quizAnswers[qi];

      const qEl = document.createElement('div');
      qEl.className = 'quiz-q';
      qEl.textContent = item.q;
      card.appendChild(qEl);

      const optsEl = document.createElement('div');
      optsEl.className = 'quiz-opts';
      item.opts.forEach((opt, oi) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'quiz-opt';
        if (chosen !== undefined) {
          if (oi === item.ans) btn.classList.add('correct');
          else if (oi === chosen) btn.classList.add('wrong');
        }
        btn.textContent = opt;
        btn.addEventListener('click', () => {
          state.quizAnswers[qi] = oi;
          renderQuiz();
        });
        optsEl.appendChild(btn);
      });
      card.appendChild(optsEl);

      if (chosen !== undefined) {
        const exp = document.createElement('div');
        exp.className = 'quiz-exp';
        exp.textContent = item.exp;
        card.appendChild(exp);
      }

      container.appendChild(card);
    });

    const score = Object.entries(state.quizAnswers).filter(([qi, ans]) => QUIZ[qi].ans === ans).length;
    document.getElementById('quiz-score').textContent = `Score: ${score} / ${QUIZ.length}`;
  }

  // Init
  renderPairBar();
  renderStageControls();
  renderComparisonLab();
  renderQuiz();
  recompute();
  engine.start();
})();
