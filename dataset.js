/**
 * dataset.js — Procedural Image-Text Pairs, Dual-Encoder Embedding Simulator,
 * CLIP Softmax vs. SigLIP Sigmoid Loss Calculator, and Zero-Shot Prompt Classifier.
 *
 * References:
 *  - CLIP:   "Learning Transferable Visual Models From Natural Language Supervision" (arXiv:2103.00020)
 *  - SigLIP: "Sigmoid Loss for Language Image Pre-Training" (arXiv:2303.15343)
 */

window.VLDataset = (function () {
  const SIZE = 224;

  function makeCanvas() {
    const c = document.createElement('canvas');
    c.width = SIZE;
    c.height = SIZE;
    return c;
  }

  /* ---------------------------------------------------------------
     1. Procedural High-Detail Sample Images (6 distinct visual scenes)
     --------------------------------------------------------------- */

  function drawTabbyCat(ctx) {
    const bg = ctx.createLinearGradient(0, 0, 0, SIZE);
    bg.addColorStop(0, '#1e3243');
    bg.addColorStop(0.65, '#375365');
    bg.addColorStop(1, '#526854');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, SIZE, SIZE);

    const glow = ctx.createRadialGradient(45, 42, 4, 45, 42, 85);
    glow.addColorStop(0, 'rgba(255, 232, 175, 0.45)');
    glow.addColorStop(1, 'rgba(255, 232, 175, 0)');
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, SIZE, SIZE);

    // Body
    ctx.fillStyle = '#b9773f';
    ctx.beginPath();
    ctx.ellipse(112, 198, 62, 50, 0, Math.PI, 2 * Math.PI);
    ctx.fill();

    ctx.fillStyle = '#f2dec2';
    ctx.beginPath();
    ctx.ellipse(112, 194, 28, 36, 0, 0, 2 * Math.PI);
    ctx.fill();

    // Ears
    const drawEar = (cx, cy, rot) => {
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(rot);
      ctx.fillStyle = '#b9773f';
      ctx.beginPath();
      ctx.moveTo(-20, 20);
      ctx.lineTo(0, -30);
      ctx.lineTo(20, 20);
      ctx.closePath();
      ctx.fill();
      ctx.fillStyle = '#e7a9a2';
      ctx.beginPath();
      ctx.moveTo(-11, 15);
      ctx.lineTo(0, -18);
      ctx.lineTo(11, 15);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    };
    drawEar(68, 62, -0.25);
    drawEar(156, 62, 0.25);

    // Head
    const headGrad = ctx.createRadialGradient(112, 105, 12, 112, 112, 62);
    headGrad.addColorStop(0, '#dfa05e');
    headGrad.addColorStop(0.7, '#ba7439');
    headGrad.addColorStop(1, '#8c4f21');
    ctx.fillStyle = headGrad;
    ctx.beginPath();
    ctx.ellipse(112, 112, 54, 49, 0, 0, 2 * Math.PI);
    ctx.fill();

    // Stripes
    ctx.strokeStyle = '#5a2e12';
    ctx.lineWidth = 3.5;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(92, 74); ctx.lineTo(101, 88); ctx.lineTo(112, 74); ctx.lineTo(123, 88); ctx.lineTo(132, 74);
    ctx.stroke();

    // Muzzle
    ctx.fillStyle = '#f5e4cd';
    ctx.beginPath();
    ctx.ellipse(102, 130, 15, 11, 0, 0, 2 * Math.PI);
    ctx.ellipse(122, 130, 15, 11, 0, 0, 2 * Math.PI);
    ctx.fill();

    // Eyes
    [89, 135].forEach((ex) => {
      ctx.fillStyle = '#a8e05f';
      ctx.beginPath();
      ctx.ellipse(ex, 106, 12, 9.5, 0, 0, 2 * Math.PI);
      ctx.fill();
      ctx.fillStyle = '#111612';
      ctx.beginPath();
      ctx.ellipse(ex, 106, 4.5, 8, 0, 0, 2 * Math.PI);
      ctx.fill();
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(ex - 3, 103, 2, 0, 2 * Math.PI);
      ctx.fill();
    });

    // Nose
    ctx.fillStyle = '#e07a85';
    ctx.beginPath();
    ctx.moveTo(106, 122);
    ctx.lineTo(118, 122);
    ctx.lineTo(112, 129);
    ctx.closePath();
    ctx.fill();

    // Whiskers
    ctx.strokeStyle = 'rgba(255,250,240,0.85)';
    ctx.lineWidth = 1.4;
    [-1, 1].forEach((dir) => {
      [-5, 0, 6].forEach((dy) => {
        ctx.beginPath();
        ctx.moveTo(112 + dir * 18, 128 + dy * 0.4);
        ctx.lineTo(112 + dir * 64, 123 + dy * 1.7);
        ctx.stroke();
      });
    });
  }

  function drawSportsCar(ctx) {
    const sky = ctx.createLinearGradient(0, 0, 0, 138);
    sky.addColorStop(0, '#131d47');
    sky.addColorStop(0.55, '#593470');
    sky.addColorStop(1, '#eb7f4b');
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, SIZE, 138);

    const sun = ctx.createRadialGradient(170, 108, 4, 170, 108, 42);
    sun.addColorStop(0, '#fff2b2');
    sun.addColorStop(0.5, 'rgba(255,162,76,0.75)');
    sun.addColorStop(1, 'rgba(255,162,76,0)');
    ctx.fillStyle = sun;
    ctx.fillRect(110, 50, 114, 90);

    // Asphalt
    const road = ctx.createLinearGradient(0, 138, 0, SIZE);
    road.addColorStop(0, '#2a2e3d');
    road.addColorStop(1, '#141720');
    ctx.fillStyle = road;
    ctx.fillRect(0, 138, SIZE, SIZE - 138);

    ctx.fillStyle = '#facc15';
    for (let x = 8; x < SIZE; x += 38) ctx.fillRect(x, 184, 22, 4);

    // Shadow
    ctx.fillStyle = 'rgba(0,0,0,0.55)';
    ctx.beginPath();
    ctx.ellipse(112, 166, 86, 13, 0, 0, 2 * Math.PI);
    ctx.fill();

    // Red Car Body
    const bodyGrad = ctx.createLinearGradient(28, 108, 196, 160);
    bodyGrad.addColorStop(0, '#ef4444');
    bodyGrad.addColorStop(0.55, '#dc2626');
    bodyGrad.addColorStop(1, '#991b1b');
    ctx.fillStyle = bodyGrad;
    ctx.beginPath();
    ctx.moveTo(24, 150);
    ctx.lineTo(30, 128);
    ctx.quadraticCurveTo(64, 122, 82, 104);
    ctx.lineTo(140, 102);
    ctx.quadraticCurveTo(164, 118, 196, 126);
    ctx.lineTo(202, 150);
    ctx.closePath();
    ctx.fill();

    // Cabin glass
    ctx.fillStyle = '#1e293b';
    ctx.beginPath();
    ctx.moveTo(86, 107);
    ctx.lineTo(137, 105);
    ctx.lineTo(156, 123);
    ctx.lineTo(74, 124);
    ctx.closePath();
    ctx.fill();

    // Headlight
    ctx.fillStyle = '#fef08a';
    ctx.beginPath();
    ctx.ellipse(193, 135, 7, 4, -0.15, 0, 2 * Math.PI);
    ctx.fill();

    // Wheels
    [64, 162].forEach((wx) => {
      ctx.fillStyle = '#0f172a';
      ctx.beginPath();
      ctx.arc(wx, 153, 19, 0, 2 * Math.PI);
      ctx.fill();
      ctx.fillStyle = '#cbd5e1';
      ctx.beginPath();
      ctx.arc(wx, 153, 11, 0, 2 * Math.PI);
      ctx.fill();
      ctx.fillStyle = '#475569';
      ctx.beginPath();
      ctx.arc(wx, 153, 4, 0, 2 * Math.PI);
      ctx.fill();
    });
  }

  function drawAlpinePeak(ctx) {
    const sky = ctx.createLinearGradient(0, 0, 0, 160);
    sky.addColorStop(0, '#0c4a6e');
    sky.addColorStop(0.6, '#38bdf8');
    sky.addColorStop(1, '#bae6fd');
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, SIZE, SIZE);

    // Distant ridge
    ctx.fillStyle = '#475569';
    ctx.beginPath();
    ctx.moveTo(0, 160);
    ctx.lineTo(54, 92);
    ctx.lineTo(110, 128);
    ctx.lineTo(174, 78);
    ctx.lineTo(SIZE, 145);
    ctx.lineTo(SIZE, 165);
    ctx.lineTo(0, 165);
    ctx.closePath();
    ctx.fill();

    // Main Peak
    ctx.fillStyle = '#334155';
    ctx.beginPath();
    ctx.moveTo(22, 164);
    ctx.lineTo(116, 42);
    ctx.lineTo(206, 164);
    ctx.closePath();
    ctx.fill();

    // Snow Cap
    ctx.fillStyle = '#f8fafc';
    ctx.beginPath();
    ctx.moveTo(116, 42);
    ctx.lineTo(146, 84);
    ctx.lineTo(130, 80);
    ctx.lineTo(118, 92);
    ctx.lineTo(104, 78);
    ctx.lineTo(86, 86);
    ctx.closePath();
    ctx.fill();

    // Alpine Lake
    const lake = ctx.createLinearGradient(0, 160, 0, SIZE);
    lake.addColorStop(0, '#0284c7');
    lake.addColorStop(1, '#0f172a');
    ctx.fillStyle = lake;
    ctx.fillRect(0, 160, SIZE, SIZE - 160);

    // Pine trees
    ctx.fillStyle = '#064e3b';
    for (let x = 12; x < SIZE; x += 24) {
      const h = 24 + ((x * 13) % 14);
      ctx.beginPath();
      ctx.moveTo(x, 162 - h);
      ctx.lineTo(x - 9, 164);
      ctx.lineTo(x + 9, 164);
      ctx.closePath();
      ctx.fill();
    }
  }

  function drawSunflower(ctx) {
    const sky = ctx.createLinearGradient(0, 0, 0, SIZE);
    sky.addColorStop(0, '#1e40af');
    sky.addColorStop(0.7, '#60a5fa');
    sky.addColorStop(1, '#166534');
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, SIZE, SIZE);

    // Stem & Leaves
    ctx.strokeStyle = '#15803d';
    ctx.lineWidth = 9;
    ctx.beginPath();
    ctx.moveTo(112, 118);
    ctx.lineTo(112, SIZE);
    ctx.stroke();

    ctx.fillStyle = '#22c55e';
    ctx.beginPath();
    ctx.ellipse(82, 178, 28, 12, -0.4, 0, 2 * Math.PI);
    ctx.ellipse(142, 186, 28, 12, 0.4, 0, 2 * Math.PI);
    ctx.fill();

    // Petals
    const numPetals = 20;
    for (let i = 0; i < numPetals; i++) {
      const a = (i / numPetals) * Math.PI * 2;
      ctx.save();
      ctx.translate(112, 102);
      ctx.rotate(a);
      ctx.fillStyle = i % 2 === 0 ? '#facc15' : '#eab308';
      ctx.beginPath();
      ctx.ellipse(42, 0, 22, 8.5, 0, 0, 2 * Math.PI);
      ctx.fill();
      ctx.restore();
    }

    // Center disc
    const disc = ctx.createRadialGradient(112, 102, 5, 112, 102, 34);
    disc.addColorStop(0, '#451a03');
    disc.addColorStop(0.7, '#78350f');
    disc.addColorStop(1, '#290f02');
    ctx.fillStyle = disc;
    ctx.beginPath();
    ctx.arc(112, 102, 33, 0, 2 * Math.PI);
    ctx.fill();
  }

  function drawEspresso(ctx) {
    const bg = ctx.createLinearGradient(0, 0, 0, SIZE);
    bg.addColorStop(0, '#29201b');
    bg.addColorStop(0.62, '#443227');
    bg.addColorStop(1, '#1c1410');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, SIZE, SIZE);

    // Table surface
    ctx.fillStyle = '#5c4033';
    ctx.fillRect(0, 146, SIZE, SIZE - 146);

    // Saucer
    ctx.fillStyle = '#e2e8f0';
    ctx.beginPath();
    ctx.ellipse(112, 168, 72, 18, 0, 0, 2 * Math.PI);
    ctx.fill();

    // Cup handle
    ctx.strokeStyle = '#f8fafc';
    ctx.lineWidth = 8;
    ctx.beginPath();
    ctx.arc(160, 128, 17, -Math.PI * 0.45, Math.PI * 0.45);
    ctx.stroke();

    // Cup body
    ctx.fillStyle = '#f8fafc';
    ctx.beginPath();
    ctx.moveTo(64, 98);
    ctx.lineTo(160, 98);
    ctx.quadraticCurveTo(156, 166, 112, 166);
    ctx.quadraticCurveTo(68, 166, 64, 98);
    ctx.closePath();
    ctx.fill();

    // Coffee crema
    ctx.fillStyle = '#78350f';
    ctx.beginPath();
    ctx.ellipse(112, 99, 44, 13, 0, 0, 2 * Math.PI);
    ctx.fill();

    // Latte heart
    ctx.fillStyle = '#fef3c7';
    ctx.beginPath();
    ctx.arc(106, 98, 6, 0, 2 * Math.PI);
    ctx.arc(118, 98, 6, 0, 2 * Math.PI);
    ctx.moveTo(100, 100);
    ctx.lineTo(112, 108);
    ctx.lineTo(124, 100);
    ctx.fill();

    // Steam
    ctx.strokeStyle = 'rgba(248, 250, 252, 0.35)';
    ctx.lineWidth = 3;
    ctx.lineCap = 'round';
    [92, 112, 132].forEach((sx, idx) => {
      ctx.beginPath();
      ctx.moveTo(sx, 82);
      ctx.bezierCurveTo(sx - 8, 64, sx + 8, 48, sx - 2 + idx * 2, 30);
      ctx.stroke();
    });
  }

  function drawSailboat(ctx) {
    const sky = ctx.createLinearGradient(0, 0, 0, 140);
    sky.addColorStop(0, '#0f172a');
    sky.addColorStop(0.5, '#1d4ed8');
    sky.addColorStop(1, '#93c5fd');
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, SIZE, 140);

    const sea = ctx.createLinearGradient(0, 140, 0, SIZE);
    sea.addColorStop(0, '#0284c7');
    sea.addColorStop(1, '#0c4a6e');
    ctx.fillStyle = sea;
    ctx.fillRect(0, 140, SIZE, SIZE - 140);

    // Mast
    ctx.strokeStyle = '#e2e8f0';
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(112, 36);
    ctx.lineTo(112, 152);
    ctx.stroke();

    // Main sail
    ctx.fillStyle = '#f8fafc';
    ctx.beginPath();
    ctx.moveTo(114, 42);
    ctx.lineTo(170, 136);
    ctx.lineTo(114, 136);
    ctx.closePath();
    ctx.fill();

    // Jib sail
    ctx.fillStyle = '#bae6fd';
    ctx.beginPath();
    ctx.moveTo(109, 52);
    ctx.lineTo(66, 134);
    ctx.lineTo(109, 134);
    ctx.closePath();
    ctx.fill();

    // Hull
    ctx.fillStyle = '#b91c1c';
    ctx.beginPath();
    ctx.moveTo(56, 148);
    ctx.lineTo(172, 148);
    ctx.lineTo(154, 168);
    ctx.lineTo(74, 168);
    ctx.closePath();
    ctx.fill();
  }

  /* ---------------------------------------------------------------
     2. Built-in 6-Pair Vision-Language Batch + Concept Vectors
     --------------------------------------------------------------- */
  // Semantic basis dimensions (8 intuitive axes so dot products behave authentically):
  // [animal, vehicle, nature/plant, mountain/water, food/drink, warm-color, cool-color, urban/object]
  const PAIRS = [
    {
      id: 'cat',
      title: 'Tabby Cat',
      caption: 'a close-up photo of a tabby cat with green eyes',
      shortCaption: 'tabby cat',
      tokens: ['[SOS]', 'a', 'photo', 'of', 'a', 'tabby', 'cat', '[EOS]'],
      vec: [0.92, 0.02, 0.08, 0.02, 0.04, 0.28, 0.14, 0.06],
      zeroShotLabels: [
        'a photo of a tabby cat',
        'a photo of a golden retriever',
        'a photo of a red sports car',
        'a photo of a snow mountain',
        'a photo of a cup of coffee'
      ],
      drawer: drawTabbyCat
    },
    {
      id: 'car',
      title: 'Sports Car',
      caption: 'a red sports car driving on a sunset highway',
      shortCaption: 'sports car',
      tokens: ['[SOS]', 'a', 'red', 'sports', 'car', 'at', 'sunset', '[EOS]'],
      vec: [0.02, 0.94, 0.03, 0.04, 0.01, 0.26, 0.06, 0.22],
      zeroShotLabels: [
        'a photo of a red sports car',
        'a photo of a sailboat on water',
        'a photo of a tabby cat',
        'a photo of a snow mountain',
        'a photo of a yellow sunflower'
      ],
      drawer: drawSportsCar
    },
    {
      id: 'mountain',
      title: 'Alpine Peak',
      caption: 'a snow-capped alpine mountain above a blue lake',
      shortCaption: 'alpine peak',
      tokens: ['[SOS]', 'snow', 'alpine', 'mountain', 'and', 'blue', 'lake', '[EOS]'],
      vec: [0.02, 0.03, 0.34, 0.88, 0.01, 0.04, 0.32, 0.04],
      zeroShotLabels: [
        'a photo of a snow mountain',
        'a photo of a sailboat on water',
        'a photo of a yellow sunflower',
        'a photo of a red sports car',
        'a photo of a tabby cat'
      ],
      drawer: drawAlpinePeak
    },
    {
      id: 'sunflower',
      title: 'Sunflower',
      caption: 'a bright yellow sunflower blooming under blue sky',
      shortCaption: 'sunflower',
      tokens: ['[SOS]', 'bright', 'yellow', 'sunflower', 'in', 'bloom', '[EOS]'],
      vec: [0.04, 0.02, 0.90, 0.10, 0.04, 0.38, 0.12, 0.02],
      zeroShotLabels: [
        'a photo of a yellow sunflower',
        'a photo of a snow mountain',
        'a photo of a tabby cat',
        'a photo of a cup of coffee',
        'a photo of a red sports car'
      ],
      drawer: drawSunflower
    },
    {
      id: 'espresso',
      title: 'Espresso Cup',
      caption: 'a steaming ceramic cup of espresso on wood',
      shortCaption: 'espresso cup',
      tokens: ['[SOS]', 'steaming', 'cup', 'of', 'espresso', 'coffee', '[EOS]'],
      vec: [0.03, 0.04, 0.06, 0.02, 0.92, 0.30, 0.03, 0.24],
      zeroShotLabels: [
        'a photo of a cup of coffee',
        'a photo of a tabby cat',
        'a photo of a yellow sunflower',
        'a photo of a sailboat on water',
        'a photo of a red sports car'
      ],
      drawer: drawEspresso
    },
    {
      id: 'sailboat',
      title: 'Sailboat',
      caption: 'a white sailboat cruising across deep ocean waves',
      shortCaption: 'sailboat',
      tokens: ['[SOS]', 'white', 'sailboat', 'on', 'ocean', 'waves', '[EOS]'],
      vec: [0.02, 0.42, 0.12, 0.78, 0.01, 0.05, 0.44, 0.12],
      zeroShotLabels: [
        'a photo of a sailboat on water',
        'a photo of a snow mountain',
        'a photo of a red sports car',
        'a photo of a cup of coffee',
        'a photo of a tabby cat'
      ],
      drawer: drawSailboat
    }
  ];

  const canvasCache = {};
  PAIRS.forEach((p) => {
    const c = makeCanvas();
    p.drawer(c.getContext('2d'));
    canvasCache[p.id] = c;
  });

  function getCanvas(id) {
    return canvasCache[id] || canvasCache[PAIRS[0].id];
  }

  function normalize(v) {
    const norm = Math.sqrt(v.reduce((s, x) => s + x * x, 0)) || 1e-8;
    return v.map((x) => x / norm);
  }

  function dot(a, b) {
    let s = 0;
    for (let i = 0; i < Math.min(a.length, b.length); i++) s += a[i] * b[i];
    return s;
  }

  /**
   * Extracts simple color/edge statistics from any uploaded image canvas
   * to synthesize a realistic normalized 8D visual embedding.
   */
  function embedCanvasPixels(imgCanvas) {
    const ctx = imgCanvas.getContext('2d');
    const { data, width, height } = ctx.getImageData(0, 0, imgCanvas.width, imgCanvas.height);
    let rSum = 0, gSum = 0, bSum = 0, warm = 0, cool = 0, green = 0, count = 0;
    const step = 4;
    for (let y = 0; y < height; y += step) {
      for (let x = 0; x < width; x += step) {
        const idx = (y * width + x) * 4;
        const r = data[idx] / 255;
        const g = data[idx + 1] / 255;
        const b = data[idx + 2] / 255;
        rSum += r; gSum += g; bSum += b;
        if (r > g && r > b) warm += 1;
        if (b > r && b >= g * 0.9) cool += 1;
        if (g > r && g > b) green += 1;
        count++;
      }
    }
    const avgR = rSum / count;
    const avgG = gSum / count;
    const avgB = bSum / count;
    const wFrac = warm / count;
    const cFrac = cool / count;
    const gFrac = green / count;

    return normalize([
      0.25 + wFrac * 0.45,
      0.15 + avgR * 0.55,
      0.20 + gFrac * 0.70,
      0.15 + cFrac * 0.75,
      0.18 + (avgR * 0.4 + avgG * 0.25) * (1 - cFrac),
      wFrac * 0.8 + avgR * 0.2,
      cFrac * 0.8 + avgB * 0.2,
      0.25 + (1 - Math.abs(avgR - avgB)) * 0.35
    ]);
  }

  /**
   * Keyword-guided text embedding in the same 8D semantic space
   * for live custom captions and zero-shot prompt testing.
   */
  function embedTextPrompt(text) {
    const t = (text || '').toLowerCase();
    const v = [0.06, 0.06, 0.06, 0.06, 0.06, 0.12, 0.12, 0.10];

    const rawRules = [
      { words: ['cat', 'kitten', 'tabby', 'feline'], idx: 0, w: 0.92 },
      { words: ['dog', 'puppy', 'retriever', 'pet', 'animal', 'bird', 'lion', 'wolf', 'fox'], idx: 0, w: 0.90 },
      { words: ['car', 'vehicle', 'sports', 'truck', 'bus', 'bike', 'plane', 'driving', 'neon', 'cyber'], idx: 1, w: 0.92 },
      { words: ['boat', 'ship', 'sailboat', 'yacht'], idx: 1, w: 0.45 },
      { words: ['flower', 'sunflower', 'plant', 'tree', 'forest', 'bloom', 'grass', 'petal', 'leaf', 'garden'], idx: 2, w: 0.90 },
      { words: ['mountain', 'alpine', 'snow', 'peak', 'lake', 'ocean', 'sea', 'water', 'wave', 'river', 'sail', 'boat'], idx: 3, w: 0.88 },
      { words: ['coffee', 'espresso', 'cup', 'tea', 'mug', 'food', 'latte', 'drink', 'cake', 'fruit', 'cafe'], idx: 4, w: 0.92 },
      { words: ['red', 'orange', 'yellow', 'sunset', 'warm', 'golden', 'sunny', 'brown'], idx: 5, w: 0.44 },
      { words: ['blue', 'sky', 'ocean', 'ice', 'snow', 'cool', 'night', 'water', 'moon', 'star'], idx: 6, w: 0.44 },
      { words: ['city', 'highway', 'road', 'building', 'wood', 'ceramic', 'table', 'indoor', 'cyber', 'futuristic'], idx: 7, w: 0.38 }
    ];

    let matched = false;
    rawRules.forEach((r) => {
      if (r.words.some((w) => t.includes(w))) {
        v[r.idx] += r.w;
        matched = true;
      }
    });

    if (!matched) {
      let h = 0;
      for (let i = 0; i < t.length; i++) h = (h * 31 + t.charCodeAt(i)) >>> 0;
      v[h % 8] += 0.72;
      v[(h >> 3) % 8] += 0.45;
    }

    return normalize(v);
  }

  function tokenizeCaption(text) {
    const clean = (text || 'a photo').trim().toLowerCase().replace(/[^a-z0-9\s'-]/g, ' ');
    const words = clean.split(/\s+/).filter(Boolean).slice(0, 10);
    return ['[SOS]', ...words, '[EOS]'];
  }

  /**
   * Procedurally paints an illustrative 224x224 visual scene matching any custom text.
   */
  function drawGeneratedScene(ctx, text) {
    const t = (text || '').toLowerCase();
    const isNight = /night|dark|moon|star|neon|cyber|space/.test(t);
    const isSunset = /sunset|golden|orange|warm|dawn|dusk/.test(t);
    const isWater = /ocean|sea|lake|water|wave|river|boat|sail/.test(t);
    const isGrass = /grass|forest|tree|garden|park|meadow|flower|sunflower|plant/.test(t);

    // 1. Sky / Backdrop
    const sky = ctx.createLinearGradient(0, 0, 0, 145);
    if (isNight) {
      sky.addColorStop(0, '#070b1e');
      sky.addColorStop(0.6, '#1e1b4b');
      sky.addColorStop(1, '#312e81');
    } else if (isSunset) {
      sky.addColorStop(0, '#1e1b4b');
      sky.addColorStop(0.55, '#be185d');
      sky.addColorStop(1, '#f59e0b');
    } else {
      sky.addColorStop(0, '#0369a1');
      sky.addColorStop(0.65, '#38bdf8');
      sky.addColorStop(1, '#bae6fd');
    }
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, SIZE, 145);

    if (isNight) {
      ctx.fillStyle = '#fef08a';
      for (let i = 0; i < 18; i++) {
        const sx = ((i * 53 + 17) % 200) + 12;
        const sy = ((i * 37 + 11) % 100) + 10;
        ctx.beginPath();
        ctx.arc(sx, sy, i % 3 === 0 ? 1.8 : 1.1, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.fillStyle = '#fef9c3';
      ctx.beginPath();
      ctx.arc(175, 42, 16, 0, Math.PI * 2);
      ctx.fill();
    } else if (/sun|sunset|sunny|bright|golden|day/.test(t)) {
      ctx.fillStyle = '#fde047';
      ctx.beginPath();
      ctx.arc(174, isSunset ? 112 : 44, 20, 0, Math.PI * 2);
      ctx.fill();
    }

    // 2. Ground / Water
    const ground = ctx.createLinearGradient(0, 145, 0, SIZE);
    if (isWater) {
      ground.addColorStop(0, '#0284c7');
      ground.addColorStop(1, '#082f49');
    } else if (isGrass) {
      ground.addColorStop(0, '#16a34a');
      ground.addColorStop(1, '#14532d');
    } else {
      ground.addColorStop(0, '#334155');
      ground.addColorStop(1, '#0f172a');
    }
    ctx.fillStyle = ground;
    ctx.fillRect(0, 145, SIZE, SIZE - 145);

    // 3. Subject rendering based on keywords
    if (/mountain|peak|snow|alpine|hill/.test(t)) {
      ctx.fillStyle = '#475569';
      ctx.beginPath();
      ctx.moveTo(26, 152); ctx.lineTo(112, 46); ctx.lineTo(198, 152);
      ctx.closePath();
      ctx.fill();
      ctx.fillStyle = '#f8fafc';
      ctx.beginPath();
      ctx.moveTo(112, 46); ctx.lineTo(138, 80); ctx.lineTo(112, 74); ctx.lineTo(86, 82);
      ctx.closePath();
      ctx.fill();
    }

    if (/car|vehicle|sports|truck|highway|neon/.test(t)) {
      ctx.fillStyle = /blue/.test(t) ? '#3b82f6' : /yellow|gold/.test(t) ? '#eab308' : '#ef4444';
      ctx.beginPath();
      ctx.moveTo(34, 150); ctx.lineTo(44, 128); ctx.lineTo(80, 108); ctx.lineTo(144, 108);
      ctx.lineTo(186, 128); ctx.lineTo(192, 150); ctx.closePath();
      ctx.fill();
      ctx.fillStyle = '#0f172a';
      [68, 156].forEach((wx) => {
        ctx.beginPath(); ctx.arc(wx, 152, 16, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = '#cbd5e1';
        ctx.beginPath(); ctx.arc(wx, 152, 8, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = '#0f172a';
      });
    } else if (/boat|sail|ship/.test(t)) {
      ctx.fillStyle = '#f8fafc';
      ctx.beginPath();
      ctx.moveTo(112, 46); ctx.lineTo(164, 134); ctx.lineTo(112, 134); ctx.closePath(); ctx.fill();
      ctx.fillStyle = '#dc2626';
      ctx.beginPath();
      ctx.moveTo(64, 142); ctx.lineTo(164, 142); ctx.lineTo(148, 162); ctx.lineTo(80, 162); ctx.closePath(); ctx.fill();
    } else if (/dog|puppy|retriever|cat|kitten|pet|fox|lion/.test(t)) {
      const fur = /black/.test(t) ? '#334155' : /white/.test(t) ? '#e2e8f0' : /cat|tabby/.test(t) ? '#c2783a' : '#d97706';
      ctx.fillStyle = fur;
      ctx.beginPath(); ctx.ellipse(112, 168, 42, 34, 0, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.arc(112, 114, 38, 0, Math.PI * 2); ctx.fill();
      // Ears
      ctx.beginPath(); ctx.ellipse(76, 108, 11, 22, 0.25, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.ellipse(148, 108, 11, 22, -0.25, 0, Math.PI * 2); ctx.fill();
      // Eyes & Nose
      ctx.fillStyle = '#0f172a';
      ctx.beginPath(); ctx.arc(98, 108, 4.5, 0, Math.PI * 2); ctx.arc(126, 108, 4.5, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.ellipse(112, 124, 7, 5, 0, 0, Math.PI * 2); ctx.fill();
    } else if (/flower|sunflower|rose|tulip|bloom/.test(t)) {
      ctx.strokeStyle = '#15803d'; ctx.lineWidth = 7;
      ctx.beginPath(); ctx.moveTo(112, 110); ctx.lineTo(112, SIZE); ctx.stroke();
      const petalCol = /red|rose/.test(t) ? '#f43f5e' : /purple/.test(t) ? '#a855f7' : '#facc15';
      for (let i = 0; i < 14; i++) {
        ctx.save();
        ctx.translate(112, 102);
        ctx.rotate((i / 14) * Math.PI * 2);
        ctx.fillStyle = petalCol;
        ctx.beginPath(); ctx.ellipse(32, 0, 18, 7, 0, 0, Math.PI * 2); ctx.fill();
        ctx.restore();
      }
      ctx.fillStyle = '#78350f';
      ctx.beginPath(); ctx.arc(112, 102, 20, 0, Math.PI * 2); ctx.fill();
    } else if (/coffee|latte|espresso|tea|cup|mug/.test(t)) {
      ctx.fillStyle = '#f8fafc';
      ctx.beginPath();
      ctx.moveTo(72, 102); ctx.lineTo(152, 102); ctx.quadraticCurveTo(148, 162, 112, 162); ctx.quadraticCurveTo(76, 162, 72, 102);
      ctx.fill();
      ctx.fillStyle = '#78350f';
      ctx.beginPath(); ctx.ellipse(112, 103, 37, 10, 0, 0, Math.PI * 2); ctx.fill();
    } else if (!/mountain|peak|snow|alpine|hill/.test(t)) {
      // Abstract multimodal geometric emblem hashed from text
      let h = 0;
      for (let i = 0; i < t.length; i++) h = (h * 31 + t.charCodeAt(i)) >>> 0;
      const hue = h % 360;
      ctx.fillStyle = `hsla(${hue}, 80%, 60%, 0.85)`;
      ctx.beginPath();
      ctx.arc(112, 112, 42, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = `hsla(${(hue + 140) % 360}, 90%, 75%, 0.9)`;
      ctx.lineWidth = 4;
      ctx.strokeRect(66, 66, 92, 92);
    }
  }

  function createCustomTextPair(text) {
    const caption = (text || 'a photo of an object').trim();
    const id = 'textgen-' + Date.now();
    const c = makeCanvas();
    drawGeneratedScene(c.getContext('2d'), caption);
    canvasCache[id] = c;

    const tokens = tokenizeCaption(caption);
    const words = tokens.slice(1, -1);
    const titleWords = words.filter((w) => !['a', 'an', 'the', 'of', 'in', 'on', 'at', 'with', 'photo', 'picture'].includes(w));
    const title = (titleWords.slice(0, 2).join(' ') || words.slice(0, 2).join(' ') || 'Custom Pair')
      .replace(/\b\w/g, (ch) => ch.toUpperCase());
    const shortCaption = words.slice(0, 3).join(' ') || 'custom text';
    const textVec = embedTextPrompt(caption);
    const pixelVec = embedCanvasPixels(c);
    // Blend semantic concept vector & rendered pixels so generated image aligns cleanly
    const vec = normalize(textVec.map((val, idx) => val * 0.72 + pixelVec[idx] * 0.28));

    return {
      id,
      title,
      caption,
      shortCaption,
      tokens,
      vec,
      textVec,
      zeroShotLabels: [
        caption,
        'a photo of a tabby cat',
        'a photo of a red sports car',
        'a photo of a snow mountain',
        'a photo of a cup of coffee'
      ],
      isGenerated: true
    };
  }

  function updatePairCaption(pair, newText) {
    const caption = (newText || '').trim();
    if (!caption) return pair;
    const tokens = tokenizeCaption(caption);
    const words = tokens.slice(1, -1);
    pair.caption = caption;
    pair.shortCaption = words.slice(0, 3).join(' ') || 'custom';
    pair.tokens = tokens;
    pair.textVec = embedTextPrompt(caption);
    pair.customCaption = true;
    return pair;
  }

  function createCustomImageEntry(imgElement, fileName) {
    const c = makeCanvas();
    const ctx = c.getContext('2d');
    const ratio = Math.min(SIZE / imgElement.width, SIZE / imgElement.height);
    const nw = imgElement.width * ratio;
    const nh = imgElement.height * ratio;
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 0, SIZE, SIZE);
    ctx.drawImage(imgElement, (SIZE - nw) / 2, (SIZE - nh) / 2, nw, nh);

    const id = 'custom-' + Date.now();
    canvasCache[id] = c;
    const cleanName = (fileName || 'Custom Image').replace(/\.[^.]+$/, '').slice(0, 20);
    const vec = embedCanvasPixels(c);
    return {
      id,
      title: cleanName,
      caption: `a photo of ${cleanName.toLowerCase()}`,
      shortCaption: cleanName.toLowerCase(),
      tokens: ['[SOS]', 'a', 'photo', 'of', ...cleanName.toLowerCase().split(/\s+/).slice(0, 3), '[EOS]'],
      vec,
      zeroShotLabels: [
        `a photo of ${cleanName.toLowerCase()}`,
        'a photo of a tabby cat',
        'a photo of a red sports car',
        'a photo of a snow mountain',
        'a photo of a yellow sunflower',
        'a photo of a cup of coffee'
      ],
      isCustom: true
    };
  }

  /* ---------------------------------------------------------------
     3. CLIP Softmax vs. SigLIP Sigmoid Loss Engine
     --------------------------------------------------------------- */
  function softmax(arr) {
    const maxV = Math.max(...arr);
    const exps = arr.map((x) => Math.exp(x - maxV));
    const sum = exps.reduce((a, b) => a + b, 0) || 1;
    return exps.map((e) => e / sum);
  }

  function sigmoid(x) {
    return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, x))));
  }

  /**
   * Computes full N×N similarity matrix, CLIP Symmetric Softmax Loss,
   * and SigLIP Pairwise Sigmoid Loss for an active batch of pairs.
   *
   * @param {Array} batchPairs - Array of N pairs (each has .vec and .textVec optional)
   * @param {Object} params - { temperature: number (e.g. 10..20), bias: number (e.g. -10) }
   */
  function computeBatchMetrics(batchPairs, params = {}) {
    const t = params.temperature ?? 12.0; // exp(t') scale factor
    const b = params.bias ?? -10.0;       // SigLIP negative-prior bias
    const n = batchPairs.length;

    const imgVecs = batchPairs.map((p) => normalize(p.vec));
    const txtVecs = batchPairs.map((p) => normalize(p.textVec || p.vec));

    const cosine = [];      // raw cosine similarity [-1, 1]
    const clipLogits = [];  // t * cosine
    const sigLogits = [];   // t * cosine + b
    const sigProbs = [];    // sigmoid(t * cosine + b)
    const sigLosses = [];   // -log sigmoid(y_ij * (t * cosine + b))

    for (let i = 0; i < n; i++) {
      const cRow = [];
      const clRow = [];
      const slRow = [];
      const spRow = [];
      const sLossRow = [];
      for (let j = 0; j < n; j++) {
        // Slight deterministic perturbation off-diagonal so pairs feel natural
        const raw = dot(imgVecs[i], txtVecs[j]);
        const isCustomCap = Boolean(batchPairs[j].customCaption);
        const cos = i === j && !isCustomCap ? Math.min(0.99, Math.max(0.86, raw)) : (i === j ? Math.min(0.99, raw) : Math.min(0.82, raw * 0.85));
        const cl = t * cos;
        const sl = t * cos + b;
        const sp = sigmoid(sl);
        const y = i === j ? 1 : -1;
        const lossIJ = Math.log(1 + Math.exp(-y * sl));

        cRow.push(cos);
        clRow.push(cl);
        slRow.push(sl);
        spRow.push(sp);
        sLossRow.push(lossIJ);
      }
      cosine.push(cRow);
      clipLogits.push(clRow);
      sigLogits.push(slRow);
      sigProbs.push(spRow);
      sigLosses.push(sLossRow);
    }

    // CLIP Symmetric Cross-Entropy: 0.5 * (CE_image_to_text + CE_text_to_image)
    const i2tProbs = clipLogits.map((row) => softmax(row));
    const t2iProbs = [];
    for (let j = 0; j < n; j++) {
      const col = clipLogits.map((row) => row[j]);
      t2iProbs.push(softmax(col));
    }

    let i2tLoss = 0;
    let t2iLoss = 0;
    for (let i = 0; i < n; i++) {
      i2tLoss += -Math.log(Math.max(1e-7, i2tProbs[i][i]));
      t2iLoss += -Math.log(Math.max(1e-7, t2iProbs[i][i]));
    }
    const clipLoss = 0.5 * (i2tLoss / n + t2iLoss / n);

    // SigLIP Pairwise Sigmoid Loss normalized by N (Eq. 1 in arXiv:2303.15343)
    let sigTotal = 0;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) sigTotal += sigLosses[i][j];
    }
    const siglipLoss = sigTotal / n;

    // Memory footprint comparison (per device across N×N logits)
    // CLIP needs global all-gather of embeddings + N×N matrix; SigLIP chunks across devices
    const clipCommOps = 'Global All-Gather (O(N²) matrix)';
    const siglipCommOps = 'Chunked Ring Exchange (O(N²/D) memory)';

    return {
      n,
      temperature: t,
      bias: b,
      cosine,
      clipLogits,
      sigLogits,
      i2tProbs,
      t2iProbs,
      sigProbs,
      sigLosses,
      clipLoss,
      siglipLoss,
      clipCommOps,
      siglipCommOps
    };
  }

  /**
   * Computes zero-shot classification probabilities for a given image embedding
   * against an arbitrary list of text prompts.
   */
  function evaluateZeroShot(imgVec, promptStrings, params = {}) {
    const t = params.temperature ?? 12.0;
    const b = params.bias ?? -10.0;
    const u = normalize(imgVec);

    const rawScores = promptStrings.map((prompt) => {
      const v = embedTextPrompt(prompt);
      const cos = dot(u, v);
      return {
        prompt,
        cosine: cos,
        clipLogit: t * cos,
        sigProb: sigmoid(t * cos + b)
      };
    });

    const clipProbs = softmax(rawScores.map((r) => r.clipLogit));
    return rawScores
      .map((r, i) => ({
        ...r,
        clipProb: clipProbs[i]
      }))
      .sort((a, c) => c.cosine - a.cosine);
  }

  return {
    PAIRS,
    getCanvas,
    normalize,
    embedCanvasPixels,
    embedTextPrompt,
    tokenizeCaption,
    createCustomImageEntry,
    createCustomTextPair,
    updatePairCaption,
    computeBatchMetrics,
    evaluateZeroShot,
    sigmoid
  };
})();
