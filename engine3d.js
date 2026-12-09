/**
 * engine3d.js — Zero-Dependency Interactive 3D Canvas Perspective Engine
 * Visualizes CLIP (arXiv:2103.00020) & SigLIP (arXiv:2303.15343) Dual-Encoder Pipelines:
 *   - 360° Orbit Camera, Scroll Zoom, Touch Support, Smooth Camera Presets, Auto-Orbit
 *   - Textured 3D Image Inputs + Vision Tower (ViT) & Text Tower (Causal Transformer)
 *   - Interactive 3D N×N Cosine Similarity & Loss Matrix (clickable cells, rows, columns)
 *   - Dynamic Loss Mode Visualization: CLIP Global Softmax All-Gather vs. SigLIP Chunked Pairwise Sigmoid
 *   - Zero-Shot Prompt Transfer 3D Fan
 */

window.CLIP3DEngine = class CLIP3DEngine {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.callbacks = callbacks;

    this.cam = {
      yaw: -0.44,
      pitch: 0.34,
      distance: 890,
      targetX: 0,
      targetY: 0,
      targetZ: 0
    };
    this.desiredCam = { ...this.cam };
    this.autoRotate = false;

    this.isDragging = false;
    this.dragMoved = false;
    this.lastMouse = { x: 0, y: 0 };
    this.hitRegions = [];
    this.hoverItem = null;

    // Simulation state
    this.stage = 3; // 0..5
    this.lossMode = 'siglip'; // 'clip' | 'siglip'
    this.selectedImg = 0;
    this.selectedTxt = 0;
    this.batchPairs = [];
    this.canvases = [];
    this.metrics = null;
    this.zeroShot = [];
    this.time = 0;

    this._bindEvents();
    this._resize();
    window.addEventListener('resize', () => this._resize());
  }

  _resize() {
    const rect = this.canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = Math.max(320, rect.width);
    this.height = Math.max(400, rect.height);
    this.canvas.width = this.width * dpr;
    this.canvas.height = this.height * dpr;
    this.dpr = dpr;
  }

  _bindEvents() {
    const c = this.canvas;
    c.addEventListener('mousedown', (e) => {
      this.isDragging = true;
      this.dragMoved = false;
      this.lastMouse = { x: e.clientX, y: e.clientY };
    });

    window.addEventListener('mousemove', (e) => {
      const rect = c.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;

      if (this.isDragging) {
        const dx = e.clientX - this.lastMouse.x;
        const dy = e.clientY - this.lastMouse.y;
        if (Math.abs(dx) + Math.abs(dy) > 3) this.dragMoved = true;
        this.desiredCam.yaw += dx * 0.0065;
        this.desiredCam.pitch = Math.max(-1.15, Math.min(1.15, this.desiredCam.pitch + dy * 0.0065));
        this.lastMouse = { x: e.clientX, y: e.clientY };
        this.autoRotate = false;
        if (this.callbacks.onAutoRotateChange) this.callbacks.onAutoRotateChange(false);
      } else if (mx >= 0 && my >= 0 && mx <= rect.width && my <= rect.height) {
        this._updateHover(mx, my);
      }
    });

    window.addEventListener('mouseup', (e) => {
      if (this.isDragging && !this.dragMoved) {
        const rect = c.getBoundingClientRect();
        this._handleClick(e.clientX - rect.left, e.clientY - rect.top);
      }
      this.isDragging = false;
    });

    c.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.desiredCam.distance = Math.max(420, Math.min(1500, this.desiredCam.distance + e.deltaY * 0.55));
    }, { passive: false });

    let lastTouch = null;
    c.addEventListener('touchstart', (e) => {
      if (e.touches.length === 1) {
        lastTouch = { x: e.touches[0].clientX, y: e.touches[0].clientY };
        this.dragMoved = false;
      }
    }, { passive: true });

    c.addEventListener('touchmove', (e) => {
      if (e.touches.length === 1 && lastTouch) {
        const dx = e.touches[0].clientX - lastTouch.x;
        const dy = e.touches[0].clientY - lastTouch.y;
        if (Math.abs(dx) + Math.abs(dy) > 3) this.dragMoved = true;
        this.desiredCam.yaw += dx * 0.007;
        this.desiredCam.pitch = Math.max(-1.15, Math.min(1.15, this.desiredCam.pitch + dy * 0.007));
        lastTouch = { x: e.touches[0].clientX, y: e.touches[0].clientY };
        this.autoRotate = false;
      }
    }, { passive: true });
  }

  _updateHover(mx, my) {
    let found = null;
    for (let i = this.hitRegions.length - 1; i >= 0; i--) {
      const h = this.hitRegions[i];
      if (mx >= h.x - h.rx && mx <= h.x + h.rx && my >= h.y - h.ry && my <= h.y + h.ry) {
        found = h;
        break;
      }
    }
    this.hoverItem = found;
    this.canvas.style.cursor = found ? 'pointer' : (this.isDragging ? 'grabbing' : 'grab');
  }

  _handleClick(mx, my) {
    this._updateHover(mx, my);
    if (!this.hoverItem) return;
    const h = this.hoverItem;
    if (h.type === 'img') {
      this.selectedImg = h.i;
      if (this.callbacks.onSelectPair) this.callbacks.onSelectPair(this.selectedImg, this.selectedTxt);
    } else if (h.type === 'txt') {
      this.selectedTxt = h.j;
      if (this.callbacks.onSelectPair) this.callbacks.onSelectPair(this.selectedImg, this.selectedTxt);
    } else if (h.type === 'cell') {
      this.selectedImg = h.i;
      this.selectedTxt = h.j;
      if (this.callbacks.onSelectPair) this.callbacks.onSelectPair(this.selectedImg, this.selectedTxt);
    }
  }

  setData({ batchPairs, canvases, metrics, zeroShot, lossMode, selectedImg, selectedTxt }) {
    this.batchPairs = batchPairs;
    this.canvases = canvases;
    this.metrics = metrics;
    this.zeroShot = zeroShot || [];
    if (lossMode) this.lossMode = lossMode;
    if (typeof selectedImg === 'number') this.selectedImg = selectedImg;
    if (typeof selectedTxt === 'number') this.selectedTxt = selectedTxt;
  }

  setStage(stage) {
    this.stage = stage;
    const presets = {
      0: { yaw: -0.30, pitch: 0.24, distance: 720, targetX: -245, targetY: 0, targetZ: 0 },
      1: { yaw: -0.46, pitch: 0.30, distance: 760, targetX: -165, targetY: 0, targetZ: 0 },
      2: { yaw: -0.44, pitch: 0.34, distance: 820, targetX: -40, targetY: 0, targetZ: 0 },
      3: { yaw: -0.40, pitch: 0.38, distance: 860, targetX: 40, targetY: 0, targetZ: 0 },
      4: { yaw: -0.34, pitch: 0.32, distance: 880, targetX: 115, targetY: 0, targetZ: 0 },
      5: { yaw: -0.38, pitch: 0.28, distance: 880, targetX: 125, targetY: 0, targetZ: 0 }
    };
    if (presets[stage]) this.desiredCam = { ...presets[stage] };
  }

  setCameraPreset(name) {
    const presets = {
      overview: { yaw: -0.44, pitch: 0.34, distance: 900, targetX: 0, targetY: 0, targetZ: 0 },
      vision: { yaw: -0.52, pitch: 0.28, distance: 620, targetX: -210, targetY: -85, targetZ: 0 },
      text: { yaw: -0.52, pitch: 0.28, distance: 620, targetX: -210, targetY: 85, targetZ: 0 },
      matrix: { yaw: -0.30, pitch: 0.44, distance: 720, targetX: 60, targetY: 0, targetZ: 0 },
      top: { yaw: 0.0, pitch: 1.05, distance: 950, targetX: 0, targetY: 0, targetZ: 0 }
    };
    if (presets[name]) this.desiredCam = { ...presets[name] };
  }

  setAutoRotate(val) {
    this.autoRotate = val;
  }

  project(x, y, z) {
    const cx = x - this.cam.targetX;
    const cy = y - this.cam.targetY;
    const cz = z - this.cam.targetZ;

    const cosY = Math.cos(this.cam.yaw);
    const sinY = Math.sin(this.cam.yaw);
    const x1 = cx * cosY - cz * sinY;
    const z1 = cx * sinY + cz * cosY;

    const cosP = Math.cos(this.cam.pitch);
    const sinP = Math.sin(this.cam.pitch);
    const y2 = cy * cosP - z1 * sinP;
    const z2 = cy * sinP + z1 * cosP;

    const camZ = z2 + this.cam.distance;
    const fov = 770;
    if (camZ < 40) return null;
    const scale = fov / camZ;
    return {
      x: this.width * 0.5 + x1 * scale,
      y: this.height * 0.52 + y2 * scale,
      scale,
      depth: camZ
    };
  }

  start() {
    const loop = (ts) => {
      this.time = ts * 0.001;
      this._step();
      this._render();
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  _step() {
    if (this.autoRotate && !this.isDragging) {
      this.desiredCam.yaw += 0.003;
    }
    const k = 0.09;
    this.cam.yaw += (this.desiredCam.yaw - this.cam.yaw) * k;
    this.cam.pitch += (this.desiredCam.pitch - this.cam.pitch) * k;
    this.cam.distance += (this.desiredCam.distance - this.cam.distance) * k;
    this.cam.targetX += (this.desiredCam.targetX - this.cam.targetX) * k;
    this.cam.targetY += (this.desiredCam.targetY - this.cam.targetY) * k;
    this.cam.targetZ += (this.desiredCam.targetZ - this.cam.targetZ) * k;
  }

  _drawQuad3D(pts, fillStyle, strokeStyle, lineWidth = 1) {
    const proj = pts.map((p) => this.project(p[0], p[1], p[2]));
    if (proj.some((p) => !p)) return null;
    const ctx = this.ctx;
    ctx.beginPath();
    ctx.moveTo(proj[0].x, proj[0].y);
    for (let i = 1; i < proj.length; i++) ctx.lineTo(proj[i].x, proj[i].y);
    ctx.closePath();
    if (fillStyle) {
      ctx.fillStyle = fillStyle;
      ctx.fill();
    }
    if (strokeStyle) {
      ctx.strokeStyle = strokeStyle;
      ctx.lineWidth = lineWidth;
      ctx.stroke();
    }
    return { proj, avgDepth: proj.reduce((s, p) => s + p.depth, 0) / proj.length };
  }

  _drawTexturedQuad3D(imgCanvas, p0, p1, p2, p3, borderCol, lineW = 1.4, alpha = 1) {
    const a = this.project(p0[0], p0[1], p0[2]);
    const b = this.project(p1[0], p1[1], p1[2]);
    const c = this.project(p2[0], p2[1], p2[2]);
    const d = this.project(p3[0], p3[1], p3[2]);
    if (!a || !b || !c || !d) return null;

    const ctx = this.ctx;
    const w = imgCanvas.width;
    const h = imgCanvas.height;

    ctx.save();
    ctx.globalAlpha = alpha;

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.lineTo(c.x, c.y);
    ctx.closePath();
    ctx.clip();
    ctx.transform((b.x - a.x) / w, (b.y - a.y) / w, (c.x - b.x) / h, (c.y - b.y) / h, a.x, a.y);
    ctx.drawImage(imgCanvas, 0, 0);
    ctx.restore();

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(c.x, c.y);
    ctx.lineTo(d.x, d.y);
    ctx.closePath();
    ctx.clip();
    ctx.transform((c.x - d.x) / w, (c.y - d.y) / w, (d.x - a.x) / h, (d.y - a.y) / h, a.x, a.y);
    ctx.drawImage(imgCanvas, 0, 0);
    ctx.restore();

    if (borderCol) {
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.lineTo(c.x, c.y);
      ctx.lineTo(d.x, d.y);
      ctx.closePath();
      ctx.strokeStyle = borderCol;
      ctx.lineWidth = lineW;
      ctx.stroke();
    }
    ctx.restore();

    return {
      cx: (a.x + b.x + c.x + d.x) * 0.25,
      cy: (a.y + b.y + c.y + d.y) * 0.25,
      depth: (a.depth + b.depth + c.depth + d.depth) * 0.25
    };
  }

  _drawBox3D(cx, cy, cz, sx, sy, sz, topCol, sideCol, frontCol, strokeCol, lineW = 1) {
    const hx = sx * 0.5;
    const hy = sy * 0.5;
    const hz = sz * 0.5;
    // Top face (y - hy)
    this._drawQuad3D(
      [[cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz + hz], [cx - hx, cy - hy, cz + hz]],
      topCol, strokeCol, lineW
    );
    // Side face (x + hx)
    this._drawQuad3D(
      [[cx + hx, cy - hy, cz - hz], [cx + hx, cy + hy, cz - hz], [cx + hx, cy + hy, cz + hz], [cx + hx, cy - hy, cz + hz]],
      sideCol, strokeCol, lineW
    );
    // Front face (z + hz)
    this._drawQuad3D(
      [[cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz], [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz]],
      frontCol, strokeCol, lineW
    );
  }

  _drawArc3D(p0, p1, liftY, color, width, dashed = false, pulsePhase = null) {
    const mid = [(p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5 + liftY, (p0[2] + p1[2]) * 0.5];
    const s = this.project(p0[0], p0[1], p0[2]);
    const m = this.project(mid[0], mid[1], mid[2]);
    const e = this.project(p1[0], p1[1], p1[2]);
    if (!s || !m || !e) return;

    const ctx = this.ctx;
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(s.x, s.y);
    ctx.quadraticCurveTo(m.x, m.y, e.x, e.y);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    if (dashed) ctx.setLineDash([5, 4]);
    ctx.stroke();

    if (pulsePhase !== null) {
      const t = (this.time * 0.55 + pulsePhase) % 1;
      const it = 1 - t;
      const px = it * it * s.x + 2 * it * t * m.x + t * t * e.x;
      const py = it * it * s.y + 2 * it * t * m.y + t * t * e.y;
      ctx.setLineDash([]);
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(px, py, Math.max(2, width * 0.95), 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  _drawLabel3D(x, y, z, text, color = '#e2e8f0', fontSize = 11, align = 'center') {
    const p = this.project(x, y, z);
    if (!p) return;
    const ctx = this.ctx;
    ctx.save();
    ctx.font = `600 ${Math.max(9, Math.round(fontSize * Math.min(1.18, p.scale)))}px Inter, system-ui, sans-serif`;
    ctx.textAlign = align;
    ctx.fillStyle = color;
    ctx.shadowColor = 'rgba(0,0,0,0.88)';
    ctx.shadowBlur = 4;
    ctx.fillText(text, p.x, p.y);
    ctx.restore();
  }

  _drawFloorGrid() {
    const ctx = this.ctx;
    const y = 175;
    ctx.save();
    ctx.lineWidth = 1;
    for (let x = -420; x <= 420; x += 60) {
      const a = this.project(x, y, -240);
      const b = this.project(x, y, 240);
      if (a && b) {
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.065)';
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      }
    }
    for (let z = -240; z <= 240; z += 60) {
      const a = this.project(-420, y, z);
      const b = this.project(420, y, z);
      if (a && b) {
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.065)';
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  _render() {
    const ctx = this.ctx;
    ctx.save();
    ctx.scale(this.dpr, this.dpr);

    const bg = ctx.createRadialGradient(this.width * 0.5, this.height * 0.45, 30, this.width * 0.5, this.height * 0.5, this.width * 0.78);
    bg.addColorStop(0, '#101d3c');
    bg.addColorStop(0.55, '#070d1d');
    bg.addColorStop(1, '#040711');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, this.width, this.height);

    this.hitRegions = [];
    this._drawFloorGrid();

    if (!this.batchPairs.length || !this.metrics) {
      ctx.restore();
      return;
    }

    const N = this.batchPairs.length;
    const drawables = [];

    // -------------------------------------------------------------
    // ZONE 1 (X = -305): Input Images (top) & Text Captions (bottom)
    // -------------------------------------------------------------
    const inputX = -305;
    const spreadZ = 180;
    const zStep = N > 1 ? spreadZ / (N - 1) : 0;
    const zStart = -spreadZ * 0.5;

    const imgPos = [];
    const txtPos = [];

    for (let i = 0; i < N; i++) {
      const z = zStart + i * zStep;
      const iy = -88;
      const ty = 88;
      imgPos.push([inputX, iy, z]);
      txtPos.push([inputX, ty, z]);

      const pair = this.batchPairs[i];
      const canvasImg = this.canvases[i];
      const isSelImg = i === this.selectedImg;
      const isSelTxt = i === this.selectedTxt;

      const ip = this.project(inputX, iy, z);
      if (ip && canvasImg) {
        drawables.push({
          depth: ip.depth,
          draw: () => {
            const sz = isSelImg ? 20 : 16;
            const border = isSelImg ? '#facc15' : 'rgba(56, 189, 248, 0.75)';
            const res = this._drawTexturedQuad3D(
              canvasImg,
              [inputX, iy - sz, z - sz],
              [inputX, iy - sz, z + sz],
              [inputX, iy + sz, z + sz],
              [inputX, iy + sz, z - sz],
              border,
              isSelImg ? 2.6 : 1.3,
              this.stage >= 0 ? 1 : 0.5
            );
            if (res) {
              this.hitRegions.push({ type: 'img', i, x: res.cx, y: res.cy, rx: 18, ry: 18 });
              if (isSelImg || i === 0 || i === N - 1) {
                this._drawLabel3D(inputX - 18, iy - sz - 8, z, `I${i + 1}`, isSelImg ? '#facc15' : '#7dd3fc', 10);
              }
            }
          }
        });
      }

      const tp = this.project(inputX, ty, z);
      if (tp) {
        drawables.push({
          depth: tp.depth,
          draw: () => {
            const fill = isSelTxt ? 'rgba(168, 85, 247, 0.92)' : 'rgba(99, 102, 241, 0.62)';
            const stroke = isSelTxt ? '#facc15' : 'rgba(192, 132, 252, 0.75)';
            this._drawBox3D(inputX, ty, z, 14, 16, 26, fill, 'rgba(79,70,229,0.55)', fill, stroke, isSelTxt ? 2.2 : 1);
            this.hitRegions.push({ type: 'txt', j: i, x: tp.x, y: tp.y, rx: 18, ry: 15 });
            if (isSelTxt || i === 0 || i === N - 1) {
              this._drawLabel3D(inputX - 24, ty + 20, z, `T${i + 1}: "${pair.shortCaption}"`, isSelTxt ? '#facc15' : '#d8b4fe', 9.5);
            }
          }
        });
      }
    }

    // -------------------------------------------------------------
    // ZONE 2 (X = -175): Dual-Encoder Towers (Vision ViT & Text Transformer)
    // -------------------------------------------------------------
    const encX = -175;
    if (this.stage >= 1) {
      // Vision Tower (top)
      const vp = this.project(encX, -88, 0);
      if (vp) {
        drawables.push({
          depth: vp.depth,
          draw: () => {
            for (let l = 0; l < 3; l++) {
              const lx = encX - 22 + l * 22;
              this._drawBox3D(
                lx, -88, 0, 14, 72, 196,
                'rgba(56, 189, 248, 0.20)',
                'rgba(14, 165, 233, 0.16)',
                'rgba(56, 189, 248, 0.24)',
                'rgba(56, 189, 248, 0.55)',
                1.1
              );
            }
            this._drawLabel3D(encX, -142, 0, 'Vision Encoder f_img(I)', '#38bdf8', 11.5);
            this._drawLabel3D(encX, -129, 0, 'ViT / So400m / RN50', '#94a3b8', 9.5);
          }
        });
      }

      // Text Tower (bottom)
      const txp = this.project(encX, 88, 0);
      if (txp) {
        drawables.push({
          depth: txp.depth,
          draw: () => {
            for (let l = 0; l < 3; l++) {
              const lx = encX - 22 + l * 22;
              this._drawBox3D(
                lx, 88, 0, 14, 62, 196,
                'rgba(168, 85, 247, 0.22)',
                'rgba(126, 34, 206, 0.16)',
                'rgba(168, 85, 247, 0.25)',
                'rgba(192, 132, 252, 0.6)',
                1.1
              );
            }
            this._drawLabel3D(encX, 142, 0, 'Text Encoder f_txt(T)', '#c084fc', 11.5);
            this._drawLabel3D(encX, 155, 0, 'Causal Transformer + [EOS]', '#94a3b8', 9.5);
          }
        });
      }
    }

    // -------------------------------------------------------------
    // ZONE 3 (X = -75): L2-Normalized Joint Embedding Vectors (u_i, v_j)
    // -------------------------------------------------------------
    const embX = -75;
    const uEmbPos = [];
    const vEmbPos = [];
    for (let i = 0; i < N; i++) {
      const z = zStart + i * zStep;
      uEmbPos.push([embX, -52, z]);
      vEmbPos.push([embX, 52, z]);
      if (this.stage >= 2) {
        const up = this.project(embX, -52, z);
        const vp2 = this.project(embX, 52, z);
        const selI = i === this.selectedImg;
        const selT = i === this.selectedTxt;
        if (up) {
          drawables.push({
            depth: up.depth,
            draw: () => {
              this._drawBox3D(
                embX, -52, z, 10, 10, 10,
                selI ? '#facc15' : '#38bdf8',
                'rgba(14,165,233,0.65)',
                selI ? '#fde047' : '#7dd3fc',
                '#ffffff', selI ? 1.8 : 0.7
              );
            }
          });
        }
        if (vp2) {
          drawables.push({
            depth: vp2.depth,
            draw: () => {
              this._drawBox3D(
                embX, 52, z, 10, 10, 10,
                selT ? '#facc15' : '#c084fc',
                'rgba(147,51,234,0.65)',
                selT ? '#fde047' : '#d8b4fe',
                '#ffffff', selT ? 1.8 : 0.7
              );
            }
          });
        }
      }
    }

    // -------------------------------------------------------------
    // ZONE 4 (X = 65): Interactive 3D N×N Similarity Matrix
    // -------------------------------------------------------------
    const matCenterX = 65;
    const matCenterY = 0;
    const cellSpacing = 32;
    const matSpan = (N - 1) * cellSpacing;

    if (this.stage >= 3) {
      // Base platform
      const mp = this.project(matCenterX, 18, 0);
      if (mp) {
        drawables.push({
          depth: mp.depth + 80,
          draw: () => {
            const half = matSpan * 0.5 + 24;
            this._drawQuad3D(
              [
                [matCenterX - half, 20, -half],
                [matCenterX + half, 20, -half],
                [matCenterX + half, 20, half],
                [matCenterX - half, 20, half]
              ],
              'rgba(15, 23, 42, 0.72)',
              'rgba(148, 163, 184, 0.25)',
              1.2
            );
            this._drawLabel3D(matCenterX, -82, 0, `${N}×${N} Pairwise Similarity Matrix`, '#f8fafc', 12);
            this._drawLabel3D(matCenterX, -68, 0, 'Rows: Image uᵢ · Cols: Text vⱼ  (Click any 3D bar)', '#94a3b8', 9.5);
          }
        });
      }

      for (let i = 0; i < N; i++) {
        for (let j = 0; j < N; j++) {
          const cx = matCenterX - matSpan * 0.5 + j * cellSpacing;
          const cz = -matSpan * 0.5 + i * cellSpacing;
          const cos = this.metrics.cosine[i][j];
          const val = this.lossMode === 'clip'
            ? this.metrics.i2tProbs[i][j]
            : this.metrics.sigProbs[i][j];

          const isDiag = i === j;
          const isSelected = i === this.selectedImg && j === this.selectedTxt;
          const isRowOrCol = i === this.selectedImg || j === this.selectedTxt;

          const barH = Math.max(5, (this.stage === 3 ? Math.max(0, cos) : val) * 58 + (isDiag ? 10 : 0));
          const cy = 20 - barH * 0.5;
          const cp = this.project(cx, cy, cz);
          if (!cp) continue;

          drawables.push({
            depth: cp.depth,
            draw: () => {
              let topCol, sideCol, frontCol, stroke;
              if (isSelected) {
                topCol = '#fde047';
                sideCol = '#ca8a04';
                frontCol = '#facc15';
                stroke = '#ffffff';
              } else if (isDiag) {
                topCol = '#34d399';
                sideCol = '#059669';
                frontCol = '#10b981';
                stroke = 'rgba(255,255,255,0.65)';
              } else if (isRowOrCol) {
                topCol = this.lossMode === 'clip' ? 'rgba(56, 189, 248, 0.78)' : 'rgba(192, 132, 252, 0.78)';
                sideCol = 'rgba(30, 58, 138, 0.7)';
                frontCol = 'rgba(56, 189, 248, 0.55)';
                stroke = 'rgba(226, 232, 240, 0.45)';
              } else {
                topCol = 'rgba(51, 65, 85, 0.7)';
                sideCol = 'rgba(15, 23, 42, 0.75)';
                frontCol = 'rgba(30, 41, 59, 0.75)';
                stroke = 'rgba(148, 163, 184, 0.22)';
              }

              this._drawBox3D(cx, cy, cz, 20, barH, 20, topCol, sideCol, frontCol, stroke, isSelected ? 2.2 : 0.9);
              this.hitRegions.push({ type: 'cell', i, j, x: cp.x, y: cp.y, rx: 12, ry: 14 });
            }
          });
        }
      }
    }

    // -------------------------------------------------------------
    // ZONE 5 (X = 255): Loss Architecture OR Zero-Shot Prompt Fan
    // -------------------------------------------------------------
    const rightX = 255;
    if (this.stage === 4) {
      const rp = this.project(rightX, 0, 0);
      if (rp) {
        drawables.push({
          depth: rp.depth,
          draw: () => {
            if (this.lossMode === 'clip') {
              // Single global all-gather synchronization cube
              this._drawBox3D(
                rightX, 0, 0, 46, 138, 160,
                'rgba(56, 189, 248, 0.16)',
                'rgba(2, 132, 199, 0.18)',
                'rgba(56, 189, 248, 0.22)',
                '#38bdf8', 1.7
              );
              this._drawLabel3D(rightX, -88, 0, 'CLIP: Global Softmax', '#38bdf8', 12);
              this._drawLabel3D(rightX, -74, 0, 'Requires Full All-Gather', '#facc15', 9.5);
              this._drawLabel3D(rightX, 88, 0, `Sym CE Loss: ${this.metrics.clipLoss.toFixed(3)}`, '#e2e8f0', 10.5);
            } else {
              // SigLIP: 3 independent chunked TPU/GPU device blocks (no global denominator)
              [-54, 0, 54].forEach((cz, idx) => {
                this._drawBox3D(
                  rightX, 0, cz, 38, 108, 38,
                  'rgba(52, 211, 153, 0.22)',
                  'rgba(5, 150, 105, 0.22)',
                  'rgba(16, 185, 129, 0.25)',
                  '#34d399', 1.5
                );
                this._drawLabel3D(rightX, 66, cz, `Chunk ${idx + 1}`, '#6ee7b7', 9.5);
              });
              this._drawLabel3D(rightX, -82, 0, 'SigLIP: Pairwise Sigmoid', '#34d399', 12);
              this._drawLabel3D(rightX, -68, 0, `Chunked (b = ${this.metrics.bias.toFixed(1)}, no softmax)`, '#facc15', 9.5);
              this._drawLabel3D(rightX, 92, 0, `Sigmoid Loss: ${this.metrics.siglipLoss.toFixed(3)}`, '#e2e8f0', 10.5);
            }
          }
        });
      }
    } else if (this.stage === 5 && this.zeroShot.length) {
      const zp = this.project(rightX, 0, 0);
      if (zp) {
        drawables.push({
          depth: zp.depth,
          draw: () => {
            this._drawLabel3D(rightX, -98, 0, 'Zero-Shot Prompt Transfer', '#facc15', 12);
            this._drawLabel3D(rightX, -84, 0, `Query: I${this.selectedImg + 1} (${this.batchPairs[this.selectedImg].title})`, '#7dd3fc', 9.5);
            const topK = this.zeroShot.slice(0, 5);
            topK.forEach((item, idx) => {
              const py = -44 + idx * 28;
              const prob = this.lossMode === 'clip' ? item.clipProb : item.sigProb;
              const bw = Math.max(12, prob * 75);
              const isWinner = idx === 0;
              this._drawBox3D(
                rightX, py, 0, bw, 16, 22,
                isWinner ? '#34d399' : '#6366f1',
                isWinner ? '#059669' : '#4338ca',
                isWinner ? '#10b981' : '#818cf8',
                isWinner ? '#ffffff' : 'rgba(226,232,240,0.45)',
                isWinner ? 1.8 : 0.9
              );
              const shortLbl = item.prompt.replace('a photo of ', '');
              this._drawLabel3D(rightX + bw * 0.5 + 14, py + 4, 0, `${shortLbl} (${(prob * 100).toFixed(1)}%)`, isWinner ? '#34d399' : '#cbd5e1', 9.5, 'left');
            });
          }
        });
      }
    }

    // Painter's sort back-to-front
    drawables.sort((a, b) => b.depth - a.depth);
    for (const d of drawables) d.draw();

    // -------------------------------------------------------------
    // Data Flow & Loss Arcs (drawn cleanly over blocks)
    // -------------------------------------------------------------
    if (this.stage >= 1) {
      for (let i = 0; i < N; i++) {
        const isSelI = i === this.selectedImg;
        const isSelT = i === this.selectedTxt;
        this._drawArc3D(
          imgPos[i],
          [encX - 24, -88, imgPos[i][2]],
          -14,
          isSelI ? 'rgba(250, 204, 21, 0.9)' : 'rgba(56, 189, 248, 0.28)',
          isSelI ? 2.1 : 1,
          false,
          isSelI ? i * 0.15 : null
        );
        this._drawArc3D(
          txtPos[i],
          [encX - 24, 88, txtPos[i][2]],
          14,
          isSelT ? 'rgba(250, 204, 21, 0.9)' : 'rgba(192, 132, 252, 0.28)',
          isSelT ? 2.1 : 1,
          false,
          isSelT ? i * 0.15 : null
        );
      }
    }

    if (this.stage >= 2) {
      for (let i = 0; i < N; i++) {
        const isSelI = i === this.selectedImg;
        const isSelT = i === this.selectedTxt;
        this._drawArc3D([encX + 24, -88, imgPos[i][2]], uEmbPos[i], -6, isSelI ? '#facc15' : 'rgba(56, 189, 248, 0.45)', isSelI ? 2.0 : 1);
        this._drawArc3D([encX + 24, 88, txtPos[i][2]], vEmbPos[i], 6, isSelT ? '#facc15' : 'rgba(192, 132, 252, 0.45)', isSelT ? 2.0 : 1);
      }
    }

    if (this.stage >= 3) {
      const selCellX = matCenterX - matSpan * 0.5 + this.selectedTxt * cellSpacing;
      const selCellZ = -matSpan * 0.5 + this.selectedImg * cellSpacing;
      this._drawArc3D(uEmbPos[this.selectedImg], [selCellX, -15, selCellZ], -28, 'rgba(56, 189, 248, 0.92)', 2.2, false, 0.1);
      this._drawArc3D(vEmbPos[this.selectedTxt], [selCellX, -15, selCellZ], 28, 'rgba(192, 132, 252, 0.92)', 2.2, false, 0.5);
    }

    if (this.stage === 4) {
      const selCellX = matCenterX - matSpan * 0.5 + this.selectedTxt * cellSpacing;
      const selCellZ = -matSpan * 0.5 + this.selectedImg * cellSpacing;
      if (this.lossMode === 'clip') {
        for (let k = 0; k < N; k++) {
          const kx = matCenterX - matSpan * 0.5 + k * cellSpacing;
          this._drawArc3D([kx, 0, selCellZ], [rightX - 24, -20 + k * 8, 0], -22, 'rgba(56, 189, 248, 0.42)', 1.2, true, k * 0.14);
        }
      } else {
        this._drawArc3D([selCellX, -10, selCellZ], [rightX - 20, 0, 0], -24, 'rgba(52, 211, 153, 0.92)', 2.3, false, 0.2);
      }
    }

    if (this.stage === 5 && this.zeroShot.length) {
      const uOrigin = uEmbPos[this.selectedImg];
      const topK = this.zeroShot.slice(0, 5);
      topK.forEach((item, idx) => {
        const py = -44 + idx * 28;
        const prob = this.lossMode === 'clip' ? item.clipProb : item.sigProb;
        this._drawArc3D(
          uOrigin,
          [rightX - 35, py, 0],
          -25,
          idx === 0 ? 'rgba(52, 211, 153, 0.92)' : 'rgba(148, 163, 184, 0.35)',
          idx === 0 ? 2.3 : 1 + prob * 1.5,
          idx !== 0,
          idx === 0 ? 0.1 : null
        );
      });
    }

    ctx.restore();
  }
};
