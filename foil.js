/* =============================================================================
   镭射箔引擎 · Foil Engine
   -----------------------------------------------------------------------------
   整页共享一个 WebGL2 上下文，按 λ = d × |dot(h, k)| / m 计算衍射波长，
   1、2、3 级衍射分别按 1、0.5、0.3 加权；一盏离屏 300px 的共享指针灯
   控制全页箔面的颜色。不支持 WebGL2 时自动切换到跟随同一盏灯的 CSS 平替。
   ============================================================================= */
(function () {
  'use strict';

  var LAMP_Z = 300;          // 灯悬在屏幕平面上方 300px（离屏灯）
  var BUF_W = 768;           // 共享绘制缓冲宽度（所有箔面共用，缩放到各自画布）
  var BUF_H = 432;           // 1.8:1
  var MAX_EDGE = 720;        // 单个箔面画布的最大像素边长，控制拷贝开销
  var PERIOD_MIN = 800;      // nm
  var PERIOD_MAX = 2200;     // nm
  var TILT_MAX = 70;         // 度
  var PRESS_TILT = 14;       // 按压时法线最多倾斜 14 度

  var doc = document;
  var root = doc.documentElement;

  /* ---------- 状态 ---------- */
  var state = {
    period: 1500,          // 光栅间距 d（nm）
    tilt: 18,             // 灯角度（度）
    lamp: { x: 0, y: 0 },  // 灯在页面坐标系中的位置
    lampReady: false,
    pointer: { x: 0, y: 0 },
    reduced: false,
    webgl: false,
    frames: 0
  };

  var foilEls = [];        // 已注册的箔面元素
  var pendingRects = [];   // 本帧测量结果
  var gl = null, program = null, buf = null, uni = {};
  var glCanvas = null;     // 共享 WebGL 画布
  var rafId = 0, lastDraw = 0, dirty = true;

  /* ---------- 工具 ---------- */
  function clamp(v, a, b) { return v < a ? a : (v > b ? b : v); }
  function rad(d) { return d * Math.PI / 180; }
  function $(sel, ctx) { return (ctx || doc).querySelector(sel); }
  function $$(sel, ctx) { return Array.prototype.slice.call((ctx || doc).querySelectorAll(sel)); }

  /* ---------- 光谱：波长 → RGB（Bruton 近似） ---------- */
  function spectrumRGB(lambda) {
    var r = 0, g = 0, b = 0, f = 1;
    if (lambda >= 380 && lambda < 440) { r = -(lambda - 440) / 60; b = 1; }
    else if (lambda < 490) { g = (lambda - 440) / 50; b = 1; }
    else if (lambda < 510) { g = 1; b = -(lambda - 510) / 20; }
    else if (lambda < 580) { r = (lambda - 510) / 70; g = 1; }
    else if (lambda < 645) { r = 1; g = -(lambda - 645) / 65; }
    else if (lambda <= 780) { r = 1; }
    else { return null; }
    if (lambda < 420) f = 0.3 + 0.7 * (lambda - 380) / 40;
    else if (lambda > 700) f = 0.3 + 0.7 * (780 - lambda) / 80;
    return [r * f, g * f, b * f];
  }

  /* 与着色器一致的衍射计算：返回 1/2/3 级对应的颜色 */
  function computeOrders(c, period) {
    var w = [1, 0.5, 0.3], out = [];
    for (var m = 1; m <= 3; m++) {
      var lam = period * c / m;
      var rgb = spectrumRGB(lam);
      if (!rgb) { out.push({ lambda: lam, rgb: [0, 0, 0], w: w[m - 1] }); continue; }
      out.push({ lambda: lam, rgb: rgb, w: w[m - 1] });
    }
    return out;
  }

  /* ---------- 着色器 ---------- */
  var VERT = `#version 300 es
in vec2 a_pos;
void main(){ gl_Position = vec4(a_pos, 0.0, 1.0); }`;

  var FRAG = `#version 300 es
precision highp float;
uniform vec2  u_res;      // 箔面缓冲区尺寸（px）
uniform vec2  u_lamp;     // 灯在箔面坐标系中的位置
uniform float u_lampZ;    // 灯离屏高度 300
uniform float u_period;   // 光栅间距 d（nm）
uniform float u_tilt;     // 法线倾斜角（弧度，含按压弯曲）
uniform int   u_pattern;  // 0 交叉光栅 1 同心刻槽 2 随机晶面
uniform float u_light;    // 1 = 浅银箔（overlay 混合） 0 = 暗银箔（screen 混合）
uniform float u_alpha;    // 箔层不透明度（照片上的箔层用低透明度）
uniform float u_falloff;  // 灯的照射衰减半径系数
out vec4 frag;

vec3 spectrum(float lambda){
  vec3 c = vec3(0.0);
  if (lambda < 380.0 || lambda > 780.0) return c;
  if (lambda < 440.0)      c = vec3(-(lambda-440.0)/60.0, 0.0, 1.0);
  else if (lambda < 490.0) c = vec3(0.0, (lambda-440.0)/50.0, 1.0);
  else if (lambda < 510.0) c = vec3(0.0, 1.0, -(lambda-510.0)/20.0);
  else if (lambda < 580.0) c = vec3((lambda-510.0)/70.0, 1.0, 0.0);
  else if (lambda < 645.0) c = vec3(1.0, -(lambda-645.0)/65.0, 0.0);
  else                     c = vec3(1.0, 0.0, 0.0);
  float f = 1.0;
  if (lambda < 420.0)      f = 0.3 + 0.7*(lambda-380.0)/40.0;
  else if (lambda > 700.0) f = 0.3 + 0.7*(780.0-lambda)/80.0;
  return c * f;
}

float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123); }

void main(){
  vec2 p = gl_FragCoord.xy;
  vec2 L = u_lamp - p;
  float dist = length(L);
  vec3 k = normalize(vec3(L, u_lampZ));          // 指向灯的单位向量

  // 表面法线 h：默认正对屏幕，按灯方向倾斜 u_tilt
  vec3 h = normalize(k * sin(u_tilt) + vec3(0.0, 0.0, 1.0) * cos(u_tilt));
  float c = abs(dot(h, k));                        // |dot(h, k)|

  // 不同刻槽图案对衍射方向的调制
  if (u_pattern == 1) {
    vec2 dir = p - u_res * 0.5;
    float aG = atan(dir.y, dir.x);
    float aL = atan(L.y, L.x);
    float g = 0.5 + 0.5 * cos(aL - aG - 1.5707963);
    c = mix(c, c * (0.25 + 0.75 * g), 0.85);
  } else if (u_pattern == 2) {
    vec2 cell = floor(p / 16.0);
    float hx = hash(cell);
    float hy = hash(cell + 19.7);
    vec3 jitter = normalize(vec3((hx - 0.5) * 1.3, (hy - 0.5) * 1.3, 1.0));
    c = abs(dot(jitter, k));
  }

  // λ = d × |dot(h, k)| / m，1/2/3 级按 1 : 0.5 : 0.3 加权
  vec3 spec = vec3(0.0);
  float w1 = 1.0, w2 = 0.5, w3 = 0.3;
  spec += w1 * spectrum(u_period * c / 1.0);
  spec += w2 * spectrum(u_period * c / 2.0);
  spec += w3 * spectrum(u_period * c / 3.0);

  // 灯的照射范围：150px 高光 + 指数衰减，其余区域保持银色
  float falloff = exp(-dist / (u_lampZ * u_falloff));
  float halo = smoothstep(190.0, 0.0, dist) * 0.55;
  spec *= falloff;

  // 银基底：沿对角线的明暗变化
  float gx = clamp(p.x / u_res.x, 0.0, 1.0);
  float gy = clamp(p.y / u_res.y, 0.0, 1.0);
  float t = clamp(gx * 0.65 + (1.0 - gy) * 0.35, 0.0, 1.0);
  vec3 base;
  if (u_light > 0.5) {
    base = vec3(0.706, 0.702, 0.749);
    base = mix(base, vec3(0.914, 0.910, 0.941), smoothstep(0.18, 0.38, t));
    base = mix(base, vec3(0.741, 0.737, 0.784), smoothstep(0.42, 0.56, t));
    base = mix(base, vec3(0.925, 0.922, 0.949), smoothstep(0.66, 0.84, t));
    base = mix(base, vec3(0.714, 0.710, 0.757), smoothstep(0.88, 1.0, t));
  } else {
    base = vec3(0.310, 0.306, 0.349);
    base = mix(base, vec3(0.639, 0.635, 0.686), smoothstep(0.18, 0.38, t));
    base = mix(base, vec3(0.369, 0.365, 0.408), smoothstep(0.42, 0.56, t));
    base = mix(base, vec3(0.678, 0.675, 0.725), smoothstep(0.66, 0.84, t));
    base = mix(base, vec3(0.341, 0.337, 0.380), smoothstep(0.88, 1.0, t));
  }

  // 叠加：浅银箔用 overlay 保住油墨对比，暗银箔用 screen
  vec3 lit = mix(1.0 - (1.0 - base) * (1.0 - spec),                  // screen
                 mix(2.0 * base * spec, 1.0 - 2.0 * (1.0 - base) * (1.0 - spec), step(0.5, base)),
                 u_light);
  // 灯位高光
  lit += vec3(halo) * (u_light > 0.5 ? 0.35 : 0.22);

  frag = vec4(clamp(lit, 0.0, 1.0), u_alpha);
}`;

  /* ---------- WebGL 初始化 ---------- */
  function initGL() {
    try {
      glCanvas = doc.createElement('canvas');
      glCanvas.width = BUF_W;
      glCanvas.height = BUF_H;
      gl = glCanvas.getContext('webgl2', { antialias: false, alpha: true, premultipliedAlpha: false });
      if (!gl) return false;

      var vs = compile(gl.VERTEX_SHADER, VERT);
      var fs = compile(gl.FRAGMENT_SHADER, FRAG);
      program = gl.createProgram();
      gl.attachShader(program, vs);
      gl.attachShader(program, fs);
      gl.linkProgram(program);
      if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
        console.warn('[foil] 着色器链接失败:', gl.getProgramInfoLog(program));
        return false;
      }
      gl.useProgram(program);

      buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
      var loc = gl.getAttribLocation(program, 'a_pos');
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

      ['u_res', 'u_lamp', 'u_lampZ', 'u_period', 'u_tilt', 'u_pattern', 'u_light', 'u_alpha', 'u_falloff'].forEach(function (n) {
        uni[n] = gl.getUniformLocation(program, n);
      });
      gl.viewport(0, 0, BUF_W, BUF_H);
      state.webgl = true;
      return true;
    } catch (e) {
      console.warn('[foil] WebGL 初始化失败，改用 CSS 平替:', e);
      return false;
    }
  }

  function compile(type, src) {
    var s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      console.warn('[foil] 着色器编译失败:', gl.getShaderInfoLog(s));
    }
    return s;
  }

  /* ---------- 元素注册 ---------- */
  function register(el) {
    if (el.__foil) return;
    el.__foil = true;

    var canvas = doc.createElement('canvas');
    canvas.className = 'foil__canvas';
    canvas.setAttribute('aria-hidden', 'true');
    el.insertBefore(canvas, el.firstChild);

    var item = {
      el: el,
      canvas: canvas,
      ctx: canvas.getContext('2d'),
      pattern: parseInt(el.getAttribute('data-foil-pattern') || '0', 10),
      light: el.getAttribute('data-foil') === 'light' ? 1 : 0,
      alpha: parseFloat(el.getAttribute('data-foil-alpha') || '1'),
      local: el.getAttribute('data-foil-local') === '1',
      bend: 0, bendV: 0, bendTarget: 0,
      w: 0, h: 0
    };
    foilEls.push(item);
    resizeCanvas(item);
  }

  function resizeCanvas(item) {
    var r = item.el.getBoundingClientRect();
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var scale = Math.min(1, MAX_EDGE / Math.max(r.width, r.height) * dpr);
    var w = Math.max(1, Math.round(r.width * dpr * scale));
    var h = Math.max(1, Math.round(r.height * dpr * scale));
    if (item.w !== w || item.h !== h) {
      item.w = w; item.h = h;
      item.canvas.width = w;
      item.canvas.height = h;
      item.canvas.style.width = '100%';
      item.canvas.style.height = '100%';
    }
  }

  /* ---------- 测量（先读后写，避免交错） ---------- */
  function measure() {
    pendingRects.length = 0;
    var vh = window.innerHeight, vw = window.innerWidth;
    for (var i = 0; i < foilEls.length; i++) {
      var el = foilEls[i].el;
      var r = el.getBoundingClientRect();
      if (r.bottom < -80 || r.top > vh + 80 || r.right < -80 || r.left > vw + 80) {
        pendingRects.push(null);
        continue;
      }
      pendingRects.push({ left: r.left, top: r.top, width: r.width, height: r.height });
    }
  }

  /* ---------- 绘制 ---------- */
  function draw() {
    if (!state.webgl) { drawCSSFallback(); return; }

    for (var i = 0; i < foilEls.length; i++) {
      var item = foilEls[i];
      var r = pendingRects[i];
      if (!r) continue;

      // 离灯太远时衍射已经衰减到不可见，保持上一帧即可，省下大量绘制
      if (!item.local) {
        var cx = r.left + r.width / 2, cy = r.top + r.height / 2;
        var dx = cx - state.lamp.x, dy = cy - state.lamp.y;
        if (dx * dx + dy * dy > 2400 * 2400) continue;
      }

      // 灯位置映射到箔面缓冲区坐标
      var sx = BUF_W / Math.max(1, r.width);
      var sy = BUF_H / Math.max(1, r.height);
      var lx = (state.lamp.x - r.left) * sx;
      var ly = (state.lamp.y - r.top) * sy;
      var falloff = 2.6;
      if (item.local) {
        // 材质样片自带一盏局部灯，始终能看清刻槽差异
        lx = BUF_W * 0.5;
        ly = BUF_H * 0.5;
        falloff = 0.45;
      }

      gl.useProgram(program);
      gl.uniform2f(uni.u_res, BUF_W, BUF_H);
      gl.uniform2f(uni.u_lamp, lx, ly);
      gl.uniform1f(uni.u_lampZ, LAMP_Z);
      gl.uniform1f(uni.u_period, state.period);
      gl.uniform1f(uni.u_tilt, rad(state.tilt) + rad(item.bend));
      gl.uniform1i(uni.u_pattern, item.pattern);
      gl.uniform1f(uni.u_light, item.light);
      gl.uniform1f(uni.u_alpha, item.alpha);
      gl.uniform1f(uni.u_falloff, falloff);
      gl.viewport(0, 0, BUF_W, BUF_H);
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      if (item.ctx) {
        item.ctx.clearRect(0, 0, item.w, item.h);
        item.ctx.drawImage(glCanvas, 0, 0, BUF_W, BUF_H, 0, 0, item.w, item.h);
      }
    }
  }

  /* ---------- CSS 平替：同一盏灯、同一套光栅公式 ---------- */
  function drawCSSFallback() {
    for (var i = 0; i < foilEls.length; i++) {
      var item = foilEls[i];
      var r = pendingRects[i];
      if (!r) continue;
      var lx = state.lamp.x - r.left;
      var ly = state.lamp.y - r.top;
      var c = cosTilt();
      var orders = computeOrders(c, state.period);
      var css = orders.map(function (o) {
        return 'rgba(' + Math.round(o.rgb[0] * 255) + ',' + Math.round(o.rgb[1] * 255) + ',' +
          Math.round(o.rgb[2] * 255) + ',' + (0.85 * o.w).toFixed(3) + ')';
      });
      var el = item.el.style;
      el.setProperty('--foil-lamp-x', lx.toFixed(1) + 'px');
      el.setProperty('--foil-lamp-y', ly.toFixed(1) + 'px');
      el.setProperty('--foil-spec-1', css[0]);
      el.setProperty('--foil-spec-2', css[1]);
      el.setProperty('--foil-spec-3', css[2]);
    }
  }

  function cosTilt() {
    // 与着色器一致的近似：灯正对表面时接近 1
    var t = rad(state.tilt);
    return clamp(Math.cos(t) * 0.85 + 0.15, 0, 1);
  }

  /* ---------- 帧循环 ---------- */
  function frame(ts) {
    rafId = requestAnimationFrame(frame);
    if (ts - lastDraw < 40) return;   // 约 25fps
    lastDraw = ts;

    // 弹簧：按压时法线弯曲，最多 14°，刚度 320、阻尼比 0.32
    var k = 320, zeta = 0.32, c = 2 * zeta * Math.sqrt(k);
    var bending = false;
    for (var i = 0; i < foilEls.length; i++) {
      var it = foilEls[i];
      if (!it.bendTarget && !it.bend && !it.bendV) continue;
      bending = true;
      var a = -k * (it.bend - it.bendTarget) - c * it.bendV;
      it.bendV += a * 0.016;
      it.bend += it.bendV * 0.016;
      if (Math.abs(it.bend - it.bendTarget) < 0.05 && Math.abs(it.bendV) < 0.05) {
        it.bend = it.bendTarget; it.bendV = 0;
      }
    }

    // 没有指针移动、没有滚动、也没有按压动画时不必重绘
    if (!dirty && !bending) return;
    dirty = false;

    measure();
    draw();
  }

  /* ---------- 交互 ---------- */
  function initPointer() {
    var onMove = function (e) {
      state.pointer.x = e.clientX;
      state.pointer.y = e.clientY;
      if (!state.reduced) {
        state.lamp.x = e.clientX;
        state.lamp.y = e.clientY;
      }
      state.lampReady = true;
      dirty = true;
    };
    window.addEventListener('pointermove', onMove, { passive: true });
    window.addEventListener('pointerdown', onMove, { passive: true });

    // 触屏：轻触处即灯
    window.addEventListener('touchmove', function (e) {
      if (!e.touches.length) return;
      state.lamp.x = e.touches[0].clientX;
      state.lamp.y = e.touches[0].clientY;
      state.lampReady = true;
      dirty = true;
    }, { passive: true });
  }

  function initPress() {
    doc.addEventListener('pointerdown', function (e) {
      var btn = e.target.closest ? e.target.closest('[data-foil-press]') : null;
      if (!btn) return;
      var item = null;
      for (var i = 0; i < foilEls.length; i++) {
        if (foilEls[i].el === btn || foilEls[i].el.contains(btn)) { item = foilEls[i]; break; }
      }
      if (item) { item.bendTarget = PRESS_TILT; dirty = true; }
    });
    doc.addEventListener('pointerup', function () {
      foilEls.forEach(function (it) { it.bendTarget = 0; });
    });
    doc.addEventListener('pointercancel', function () {
      foilEls.forEach(function (it) { it.bendTarget = 0; });
    });
  }


  /* ---------- 兑换码字段 ---------- */
  function initRedeemField() {
    var input = $('#redeem-code');
    if (!input) return;
    var status = $('#redeem-status');
    input.addEventListener('input', function () {
      var raw = input.value.toUpperCase().replace(/[^A-Z0-9]/g, '').slice(0, 12);
      var out = (raw.match(/.{1,4}/g) || []).join('-');
      input.value = out;
      var ok = /^([A-Z0-9]{4}-){2}[A-Z0-9]{4}$/.test(out);
      input.setAttribute('aria-invalid', ok ? 'false' : 'true');
      if (status) {
        status.textContent = ok
          ? '格式完整：' + out
          : (out.length ? '还差 ' + (12 - raw.length) + ' 位，格式 XXXX-XXXX-XXXX' : '请输入 12 位兑换码');
        status.dataset.state = ok ? 'valid' : 'incomplete';
      }
    });
  }

  /* ---------- 初始化 ---------- */
  function init() {
    state.reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    $$('[data-foil]').forEach(register);

    initGL();

    // 减少动态：把灯固定在画面偏右上，只绘制一次
    if (state.reduced) {
      state.lamp.x = window.innerWidth * 0.68;
      state.lamp.y = window.innerHeight * 0.24;
      state.lampReady = true;
    } else {
      state.lamp.x = window.innerWidth * 0.5;
      state.lamp.y = window.innerHeight * 0.34;
      initPointer();
    }

    initPress();
    initRedeemField();

    var onResize = function () {
      foilEls.forEach(resizeCanvas);
      if (state.reduced) {
        state.lamp.x = window.innerWidth * 0.68;
        state.lamp.y = window.innerHeight * 0.24;
      }
      dirty = true;
      measure();
      draw();
    };
    window.addEventListener('resize', onResize, { passive: true });
    window.addEventListener('scroll', function () {
      dirty = true;
      measure(); draw();
    }, { passive: true });

    measure();
    draw();
    rafId = requestAnimationFrame(frame);

    root.classList.add(state.webgl ? 'has-webgl' : 'has-css-foil');
    root.classList.add(state.reduced ? 'reduced-motion' : 'full-motion');
  }

  if (doc.readyState === 'loading') {
    doc.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
