/* CritiQ AI — Interactive 3D Sentiment Constellation (Three.js) */

window.Sentiment3D = (() => {
  let renderer, scene, camera, stageGroup;
  let coreMesh, coreHalo, coreRing, particleCloud, particleMat;
  let rimLight, posLight, negLight;
  let filamentLines = {};
  let modelNodes = {};
  let projectedItems = [];

  const MODEL_META = {
    logistic_regression: {
      key: "logistic_regression",
      tagId: "node-tag-lr",
      scoreId: "node-score-lr",
      label: "LR",
      baseColor: 0x0071e3,
      radius: 0.145,
      benchAngle: -2.05,
      benchY: 0.42,
      benchZ: 0.72,
      benchAcc: 0.903,
      liveY: 0.52,
      liveZ: 0.28,
    },
    lstm: {
      key: "lstm",
      tagId: "node-tag-lstm",
      scoreId: "node-score-lstm",
      label: "LSTM",
      baseColor: 0x7c3aed,
      radius: 0.165,
      benchAngle: 2.25,
      benchY: -0.44,
      benchZ: -0.68,
      benchAcc: 0.8564,
      liveY: -0.52,
      liveZ: -0.25,
    },
    distilbert: {
      key: "distilbert",
      tagId: "node-tag-bert",
      scoreId: "node-score-bert",
      label: "DistilBERT",
      baseColor: 0x0f766e,
      radius: 0.195,
      benchAngle: 0.35,
      benchY: 0.16,
      benchZ: 0.88,
      benchAcc: 0.913,
      liveY: 0.06,
      liveZ: 0.44,
    },
  };

  const COLORS = {
    neutral: 0x0071e3,
    analyzing: 0x5856d6,
    positive: 0x28cd41,
    negative: 0xff3b30,
    split: 0xf59e0b,
  };

  const state = {
    mode: "benchmark", // "benchmark" | "live" | "analyzing"
    focusedKey: null,
    targetConsensusX: 0,
    consensusX: 0,
    curCoreColor: null,
    tgtCoreColor: null,
    curParticleColor: null,
    tgtParticleColor: null,
    pulse: 0,
    speed: 1,
    tgtSpeed: 1,
    benchOrbit: 0,
  };

  const pointer = { x: 0, y: 0, targetX: 0, targetY: 0 };
  const drag = {
    active: false,
    lastX: 0,
    lastY: 0,
    rotX: 0.14,
    rotY: 0.06,
    velX: 0,
    velY: 0,
    targetRotX: 0.14,
    targetRotY: 0.06,
  };

  const AXIS_HALF = 1.9;
  const _tmpVec = typeof THREE !== "undefined" ? new THREE.Vector3() : null;

  function hasWebGL() {
    try {
      const c = document.createElement("canvas");
      return !!(window.WebGLRenderingContext && (c.getContext("webgl") || c.getContext("experimental-webgl")));
    } catch {
      return false;
    }
  }

  function buildAxis(group) {
    // Sleek central polarity rail (-1 Negative <-> +1 Positive)
    const railGeo = new THREE.CylinderGeometry(0.011, 0.011, AXIS_HALF * 2, 16);
    railGeo.rotateZ(Math.PI / 2);
    const railMat = new THREE.MeshPhysicalMaterial({
      color: 0xbec5d1,
      metalness: 0.35,
      roughness: 0.3,
      transparent: true,
      opacity: 0.65,
    });
    const rail = new THREE.Mesh(railGeo, railMat);
    group.add(rail);

    // Subtle colored gradient segments near poles
    const negCapGeo = new THREE.SphereGeometry(0.075, 24, 24);
    const negCapMat = new THREE.MeshPhysicalMaterial({
      color: COLORS.negative,
      emissive: COLORS.negative,
      emissiveIntensity: 0.45,
      roughness: 0.25,
      clearcoat: 1.0,
    });
    const negCap = new THREE.Mesh(negCapGeo, negCapMat);
    negCap.position.set(-AXIS_HALF, 0, 0);
    group.add(negCap);

    const posCapGeo = new THREE.SphereGeometry(0.075, 24, 24);
    const posCapMat = new THREE.MeshPhysicalMaterial({
      color: COLORS.positive,
      emissive: COLORS.positive,
      emissiveIntensity: 0.45,
      roughness: 0.25,
      clearcoat: 1.0,
    });
    const posCap = new THREE.Mesh(posCapGeo, posCapMat);
    posCap.position.set(AXIS_HALF, 0, 0);
    group.add(posCap);

    // Precision tick marks along the polarity axis
    const tickMat = new THREE.MeshBasicMaterial({ color: 0x9aa3b2, transparent: true, opacity: 0.5 });
    for (let i = -3; i <= 3; i++) {
      if (i === 0) continue;
      const tickH = Math.abs(i) === 2 ? 0.14 : 0.08;
      const tickGeo = new THREE.CylinderGeometry(0.006, 0.006, tickH, 8);
      const tick = new THREE.Mesh(tickGeo, tickMat);
      tick.position.set((i / 4) * AXIS_HALF, 0, 0);
      group.add(tick);
    }

    // Precision outer astrolabe rings
    const ringMatA = new THREE.MeshBasicMaterial({ color: 0xcbd2de, transparent: true, opacity: 0.42 });
    const ringEq = new THREE.Mesh(new THREE.TorusGeometry(1.48, 0.007, 12, 128), ringMatA);
    ringEq.rotation.x = Math.PI / 2;
    group.add(ringEq);

    const ringMatB = new THREE.MeshBasicMaterial({ color: 0xbfc8d8, transparent: true, opacity: 0.34 });
    const ringMer = new THREE.Mesh(new THREE.TorusGeometry(1.48, 0.007, 12, 128), ringMatB);
    ringMer.rotation.y = Math.PI / 2;
    group.add(ringMer);

    const ringTilt = new THREE.Mesh(
      new THREE.TorusGeometry(1.88, 0.006, 12, 140),
      new THREE.MeshBasicMaterial({ color: 0xd0d7e2, transparent: true, opacity: 0.3 })
    );
    ringTilt.rotation.set(0.62, 0.2, 0.28);
    group.add(ringTilt);
  }

  function buildParticles(group) {
    const count = 150;
    const positions = new Float32Array(count * 3);
    const seeds = new Float32Array(count);

    for (let i = 0; i < count; i++) {
      const r = 1.05 + Math.random() * 1.15;
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      positions[i * 3] = r * Math.sin(phi) * Math.cos(theta) * 1.15;
      positions[i * 3 + 1] = r * Math.cos(phi) * 0.72;
      positions[i * 3 + 2] = r * Math.sin(phi) * Math.sin(theta) * 0.85;
      seeds[i] = Math.random() * Math.PI * 2;
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geo.userData.basePositions = new Float32Array(positions);
    geo.userData.seeds = seeds;

    particleMat = new THREE.PointsMaterial({
      color: COLORS.neutral,
      size: 0.042,
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
    });
    particleCloud = new THREE.Points(geo, particleMat);
    group.add(particleCloud);
  }

  function buildCore(group) {
    const coreGeo = new THREE.SphereGeometry(0.28, 48, 48);
    const coreMat = new THREE.MeshPhysicalMaterial({
      color: COLORS.neutral,
      emissive: COLORS.neutral,
      emissiveIntensity: 0.22,
      metalness: 0.18,
      roughness: 0.14,
      clearcoat: 1.0,
      clearcoatRoughness: 0.08,
    });
    coreMesh = new THREE.Mesh(coreGeo, coreMat);
    group.add(coreMesh);

    const haloGeo = new THREE.SphereGeometry(0.42, 32, 32);
    const haloMat = new THREE.MeshBasicMaterial({
      color: COLORS.neutral,
      transparent: true,
      opacity: 0.13,
      depthWrite: false,
    });
    coreHalo = new THREE.Mesh(haloGeo, haloMat);
    coreMesh.add(coreHalo);

    const coreRingGeo = new THREE.TorusGeometry(0.39, 0.012, 16, 90);
    const coreRingMat = new THREE.MeshPhysicalMaterial({
      color: 0xffffff,
      metalness: 0.65,
      roughness: 0.2,
      clearcoat: 1.0,
    });
    coreRing = new THREE.Mesh(coreRingGeo, coreRingMat);
    coreRing.rotation.set(1.15, 0.35, 0);
    coreMesh.add(coreRing);
  }

  function buildModelNodes(group) {
    Object.values(MODEL_META).forEach((meta) => {
      const holder = new THREE.Group();

      const sphereGeo = new THREE.SphereGeometry(meta.radius, 36, 36);
      const sphereMat = new THREE.MeshPhysicalMaterial({
        color: meta.baseColor,
        emissive: meta.baseColor,
        emissiveIntensity: 0.18,
        metalness: 0.22,
        roughness: 0.18,
        clearcoat: 1.0,
        clearcoatRoughness: 0.1,
      });
      const sphere = new THREE.Mesh(sphereGeo, sphereMat);
      holder.add(sphere);

      // Soft node halo
      const halo = new THREE.Mesh(
        new THREE.SphereGeometry(meta.radius * 1.48, 24, 24),
        new THREE.MeshBasicMaterial({
          color: meta.baseColor,
          transparent: true,
          opacity: 0.11,
          depthWrite: false,
        })
      );
      holder.add(halo);

      // Flagship DistilBERT orbital collar
      let collar = null;
      if (meta.key === "distilbert") {
        collar = new THREE.Mesh(
          new THREE.TorusGeometry(meta.radius * 1.55, 0.013, 12, 64),
          new THREE.MeshPhysicalMaterial({
            color: meta.baseColor,
            metalness: 0.4,
            roughness: 0.2,
            transparent: true,
            opacity: 0.72,
          })
        );
        collar.rotation.set(1.1, 0.4, 0);
        holder.add(collar);
      }

      // Live energy filament from model node -> consensus core
      const lineGeo = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(0, 0, 0),
        new THREE.Vector3(0, 0, 0),
      ]);
      const lineMat = new THREE.LineBasicMaterial({
        color: meta.baseColor,
        transparent: true,
        opacity: 0.48,
      });
      const line = new THREE.Line(lineGeo, lineMat);
      group.add(line);

      group.add(holder);
      modelNodes[meta.key] = {
        meta,
        group: holder,
        sphere,
        halo,
        collar,
        line,
        curPos: new THREE.Vector3(0, meta.benchY, meta.benchZ),
        tgtPos: new THREE.Vector3(0, meta.benchY, meta.benchZ),
        curColor: new THREE.Color(meta.baseColor),
        tgtColor: new THREE.Color(meta.baseColor),
        tagEl: document.getElementById(meta.tagId),
        scoreEl: document.getElementById(meta.scoreId),
      };
      filamentLines[meta.key] = line;

      // Wire interactive tag hover & click
      const tag = modelNodes[meta.key].tagEl;
      if (tag) {
        tag.addEventListener("pointerenter", () => {
          state.focusedKey = meta.key;
          tag.classList.add("is-focused");
        });
        tag.addEventListener("pointerleave", () => {
          if (state.focusedKey === meta.key) state.focusedKey = null;
          tag.classList.remove("is-focused");
        });
        tag.addEventListener("click", () => {
          const cmpBtn = document.querySelector('.nav-item[data-page="comparison"]');
          if (cmpBtn) cmpBtn.click();
        });
      }
    });

    projectedItems = [
      { id: "pole-tag-neg", localPos: new THREE.Vector3(-AXIS_HALF - 0.02, -0.34, 0), kind: "pole" },
      { id: "pole-tag-pos", localPos: new THREE.Vector3(AXIS_HALF + 0.02, -0.34, 0), kind: "pole" },
    ];
  }

  function init() {
    const canvas = document.getElementById("hero-3d-canvas");
    if (!canvas || !window.THREE || !hasWebGL()) return;

    state.curCoreColor = new THREE.Color(COLORS.neutral);
    state.tgtCoreColor = new THREE.Color(COLORS.neutral);
    state.curParticleColor = new THREE.Color(COLORS.neutral);
    state.tgtParticleColor = new THREE.Color(COLORS.neutral);

    const parent = canvas.parentElement;
    const w = parent ? parent.clientWidth : 520;
    const h = parent ? parent.clientHeight : 420;

    scene = new THREE.Scene();
    camera = new THREE.PerspectiveCamera(34, w / Math.max(h, 1), 0.1, 100);
    camera.position.set(0, 0.25, 6.25);
    fitCamera(w / Math.max(h, 1));

    renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true, powerPreference: "high-performance" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(w, h);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.12;

    // Bright studio lighting
    const hemi = new THREE.HemisphereLight(0xffffff, 0xd9e0ec, 1.45);
    const key = new THREE.DirectionalLight(0xffffff, 1.75);
    key.position.set(4, 6, 6);
    const fill = new THREE.DirectionalLight(0xeef3ff, 0.9);
    fill.position.set(-5, 2, 4);
    negLight = new THREE.PointLight(COLORS.negative, 0.9, 10);
    negLight.position.set(-3.2, 0.4, 2.5);
    posLight = new THREE.PointLight(COLORS.positive, 0.9, 10);
    posLight.position.set(3.2, 0.4, 2.5);
    rimLight = new THREE.PointLight(COLORS.neutral, 1.1, 14);
    rimLight.position.set(0, -1.8, 3.6);
    scene.add(hemi, key, fill, negLight, posLight, rimLight);

    stageGroup = new THREE.Group();
    stageGroup.position.y = 0.22; // Clear room for bottom quick-probe dock
    scene.add(stageGroup);

    buildAxis(stageGroup);
    buildParticles(stageGroup);
    buildCore(stageGroup);
    buildModelNodes(stageGroup);

    canvas.addEventListener("pointerdown", (e) => {
      drag.active = true;
      drag.lastX = e.clientX;
      drag.lastY = e.clientY;
      drag.velX = 0;
      drag.velY = 0;
    });
    window.addEventListener("pointerup", () => {
      drag.active = false;
    });
    window.addEventListener("pointermove", (e) => {
      pointer.targetX = (e.clientX / window.innerWidth - 0.5) * 2;
      pointer.targetY = -(e.clientY / window.innerHeight - 0.5) * 2;
      if (!drag.active) return;
      const dx = e.clientX - drag.lastX;
      const dy = e.clientY - drag.lastY;
      drag.lastX = e.clientX;
      drag.lastY = e.clientY;
      drag.velY = dx * 0.008;
      drag.velX = dy * 0.007;
      drag.targetRotY += drag.velY;
      drag.targetRotX = Math.max(-0.95, Math.min(0.95, drag.targetRotX + drag.velX));
    });

    window.addEventListener("resize", resize);
    requestAnimationFrame(animate);
  }

  function fitCamera(aspect) {
    if (!camera) return;
    // Pull camera back slightly on narrower containers so both polarity poles stay comfortably framed
    const baseZ = aspect < 1.25 ? 6.25 * (1.25 / Math.max(aspect, 0.72)) : 6.25;
    camera.position.z = Math.min(9.2, baseZ);
  }

  function resize() {
    const canvas = document.getElementById("hero-3d-canvas");
    if (!renderer || !camera || !canvas || !canvas.parentElement) return;
    const w = canvas.parentElement.clientWidth;
    const h = canvas.parentElement.clientHeight;
    if (w > 0 && h > 0) {
      camera.aspect = w / h;
      fitCamera(w / h);
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    }
  }

  function updateStatusPill(text, tone = "neutral") {
    const pill = document.getElementById("core-mood-label");
    const label = document.getElementById("stage-status-text");
    if (label) label.textContent = text;
    if (pill) {
      pill.classList.remove("is-positive", "is-negative", "is-analyzing", "is-split");
      if (tone === "positive") pill.classList.add("is-positive");
      if (tone === "negative") pill.classList.add("is-negative");
      if (tone === "analyzing") pill.classList.add("is-analyzing");
      if (tone === "split") pill.classList.add("is-split");
    }
  }

  function setBenchmarks(models) {
    if (!models) return;
    Object.entries(models).forEach(([key, info]) => {
      const node = modelNodes[key];
      if (!node || !info || typeof info.accuracy !== "number") return;
      node.meta.benchAcc = info.accuracy;
      if (state.mode === "benchmark" && node.scoreEl) {
        node.scoreEl.textContent = `${(info.accuracy * 100).toFixed(1)}%`;
      }
    });
  }

  function resetToBenchmark() {
    state.mode = "benchmark";
    state.targetConsensusX = 0;
    state.tgtSpeed = 1;
    state.pulse = 0.16;
    if (state.tgtCoreColor) state.tgtCoreColor.setHex(COLORS.neutral);
    if (state.tgtParticleColor) state.tgtParticleColor.setHex(COLORS.neutral);
    drag.targetRotX = 0.14;
    drag.targetRotY = 0.06;

    Object.values(modelNodes).forEach((node) => {
      node.tgtColor.setHex(node.meta.baseColor);
      if (node.scoreEl) {
        node.scoreEl.textContent = `${(node.meta.benchAcc * 100).toFixed(1)}%`;
      }
      if (node.tagEl) {
        node.tagEl.classList.remove("verdict-pos", "verdict-neg");
      }
    });

    updateStatusPill("Benchmark Space · Drag to orbit", "neutral");
  }

  function setMood(mood = "idle") {
    if (!window.THREE || !state.tgtCoreColor) return;
    if (mood === "idle") {
      resetToBenchmark();
      return;
    }
    if (mood === "analyzing") {
      state.mode = "analyzing";
      state.tgtCoreColor.setHex(COLORS.analyzing);
      state.tgtParticleColor.setHex(COLORS.analyzing);
      state.tgtSpeed = 3.2;
      state.pulse = 0.25;
      updateStatusPill("Running 3 models…", "analyzing");
      return;
    }
    if (mood === "Positive") {
      state.tgtCoreColor.setHex(COLORS.positive);
      state.tgtParticleColor.setHex(COLORS.positive);
      state.tgtSpeed = 1.25;
      state.pulse = 0.25;
    } else if (mood === "Negative") {
      state.tgtCoreColor.setHex(COLORS.negative);
      state.tgtParticleColor.setHex(COLORS.negative);
      state.tgtSpeed = 1.25;
      state.pulse = 0.25;
    }
  }

  function pulseInference() {
    setMood("analyzing");
  }

  function setComparison(comparison) {
    if (!comparison || !comparison.models || !window.THREE) return;
    state.mode = "live";
    state.pulse = 0.34;
    state.tgtSpeed = 1.0;

    // Gently frame the polarity axis horizontally so divergence reads immediately
    drag.targetRotX = 0.1;
    drag.targetRotY = 0;

    const polarityVals = [];
    let posVotes = 0;
    let negVotes = 0;

    Object.entries(modelNodes).forEach(([key, node]) => {
      const m = comparison.models[key];
      if (!m || !m.available) return;
      const pPos = typeof m.positive_prob === "number" ? m.positive_prob : 0.5;
      const polarity = pPos * 2 - 1; // -1 (Negative) .. +1 (Positive)
      polarityVals.push(polarity);

      const x = polarity * (AXIS_HALF - 0.14);
      node.tgtPos.set(x, node.meta.liveY, node.meta.liveZ);

      const isPos = m.sentiment === "Positive";
      if (isPos) posVotes += 1;
      else negVotes += 1;

      node.tgtColor.setHex(isPos ? COLORS.positive : COLORS.negative);
      if (node.scoreEl) {
        const pct = Math.round(m.confidence ?? Math.max(pPos, 1 - pPos) * 100);
        node.scoreEl.textContent = `${isPos ? "+" : "−"}${pct}%`;
      }
      if (node.tagEl) {
        node.tagEl.classList.toggle("verdict-pos", isPos);
        node.tagEl.classList.toggle("verdict-neg", !isPos);
      }
    });

    if (polarityVals.length > 0) {
      const avgPol = polarityVals.reduce((a, b) => a + b, 0) / polarityVals.length;
      state.targetConsensusX = avgPol * (AXIS_HALF - 0.25);

      const summary = comparison.summary || {};
      const unanimous = summary.unanimous_agreement ?? (posVotes === 0 || negVotes === 0);
      const consensus = summary.consensus_sentiment || (avgPol >= 0 ? "Positive" : "Negative");
      const avgConf = summary.avg_confidence != null ? Number(summary.avg_confidence).toFixed(1) : "—";

      if (!unanimous) {
        state.tgtCoreColor.setHex(COLORS.split);
        state.tgtParticleColor.setHex(COLORS.split);
        updateStatusPill(`Split verdict · ${posVotes} Pos / ${negVotes} Neg`, "split");
      } else if (consensus === "Positive") {
        state.tgtCoreColor.setHex(COLORS.positive);
        state.tgtParticleColor.setHex(COLORS.positive);
        updateStatusPill(`Positive · ${avgConf}% · 3/3 agree`, "positive");
      } else {
        state.tgtCoreColor.setHex(COLORS.negative);
        state.tgtParticleColor.setHex(COLORS.negative);
        updateStatusPill(`Negative · ${avgConf}% · 3/3 agree`, "negative");
      }
    }
  }

  function projectToScreen(localVec, el, w, h, offsetY = 0, padX = 48) {
    if (!el || !camera || !stageGroup || !_tmpVec) return;
    _tmpVec.copy(localVec);
    stageGroup.localToWorld(_tmpVec);
    _tmpVec.project(camera);

    const rawX = (_tmpVec.x * 0.5 + 0.5) * w;
    const rawY = (-_tmpVec.y * 0.5 + 0.5) * h + offsetY;
    const sx = Math.max(padX, Math.min(w - padX, rawX));
    const sy = Math.max(54, Math.min(h - 94, rawY));
    const depth = _tmpVec.z; // smaller = closer
    const opacity = depth > 1 ? 0 : Math.max(0.58, Math.min(1, 1.35 - depth * 0.45));
    el.style.transform = `translate(-50%, -50%) translate3d(${sx.toFixed(1)}px, ${sy.toFixed(1)}px, 0)`;
    el.style.opacity = opacity.toFixed(2);
    el.style.zIndex = depth < 0.85 ? "4" : "2";
  }

  function animate(now) {
    requestAnimationFrame(animate);
    if (!renderer || !scene || !camera || !stageGroup) return;

    const t = now * 0.001;
    pointer.x += (pointer.targetX - pointer.x) * 0.05;
    pointer.y += (pointer.targetY - pointer.y) * 0.05;
    state.speed += (state.tgtSpeed - state.speed) * 0.06;
    state.pulse *= 0.92;

    if (!drag.active) {
      drag.targetRotY += drag.velY;
      drag.targetRotX = Math.max(-0.95, Math.min(0.95, drag.targetRotX + drag.velX));
      drag.velX *= 0.92;
      drag.velY *= 0.92;
      if (state.mode === "benchmark") {
        // Gentle architectural sway keeps - Negative left and + Positive right until dragged
        if (Math.abs(drag.velY) < 0.0005 && Math.abs(drag.targetRotY) < 0.35) {
          drag.targetRotY += (Math.sin(t * 0.35) * 0.14 - drag.targetRotY) * 0.02;
        }
      } else if (state.mode === "analyzing") {
        drag.targetRotY += 0.008 * state.speed;
      }
    }

    drag.rotX += (drag.targetRotX + pointer.y * 0.07 - drag.rotX) * 0.08;
    drag.rotY += (drag.targetRotY + pointer.x * 0.09 - drag.rotY) * 0.08;
    stageGroup.rotation.x = drag.rotX;
    stageGroup.rotation.y = drag.rotY;
    stageGroup.position.y = 0.22 + Math.sin(t * 1.25) * 0.035;

    // Consensus core motion & color lerp
    state.consensusX += (state.targetConsensusX - state.consensusX) * 0.08;
    coreMesh.position.set(state.consensusX, Math.sin(t * 1.8) * 0.03, 0);
    const coreScale = 1 + state.pulse * 0.28 + Math.sin(t * 2.1) * 0.025;
    coreMesh.scale.setScalar(coreScale);
    coreRing.rotation.z += 0.012 * state.speed;
    coreRing.rotation.y += 0.006 * state.speed;

    state.curCoreColor.lerp(state.tgtCoreColor, 0.08);
    coreMesh.material.color.copy(state.curCoreColor);
    coreMesh.material.emissive.copy(state.curCoreColor);
    coreHalo.material.color.copy(state.curCoreColor);
    rimLight.color.copy(state.curCoreColor);

    state.curParticleColor.lerp(state.tgtParticleColor, 0.06);
    particleMat.color.copy(state.curParticleColor);

    // Subtle particle drift toward consensus side
    particleCloud.rotation.y += 0.0012 * state.speed;
    particleCloud.position.x += (state.consensusX * 0.22 - particleCloud.position.x) * 0.03;

    // Update model nodes & energy filaments
    state.benchOrbit += 0.0055 * state.speed;
    Object.values(modelNodes).forEach((node) => {
      const m = node.meta;
      if (state.mode === "benchmark") {
        // Orbit radius scales slightly with real benchmark accuracy (tighter = higher acc)
        const r = 1.18 + (0.93 - Math.min(0.92, m.benchAcc)) * 4.8;
        const ang = m.benchAngle + state.benchOrbit;
        node.tgtPos.set(
          Math.cos(ang) * r,
          m.benchY + Math.sin(t * 1.1 + m.benchAngle) * 0.09,
          Math.sin(ang) * r * 0.72
        );
      } else if (state.mode === "analyzing") {
        const ang = m.benchAngle + state.benchOrbit * 2.8;
        node.tgtPos.set(
          Math.cos(ang) * 0.92,
          Math.sin(ang * 1.4) * 0.55,
          Math.sin(ang) * 0.65
        );
      } else {
        // Live mode: gentle float near predicted polarity X
        const baseY = m.liveY + Math.sin(t * 1.4 + m.benchAngle) * 0.05;
        node.tgtPos.y = baseY;
      }

      node.curPos.lerp(node.tgtPos, state.mode === "live" ? 0.09 : 0.06);
      node.group.position.copy(node.curPos);

      const isFocus = state.focusedKey === m.key;
      const targetScale = isFocus ? 1.28 : 1.0;
      node.group.scale.lerp(new THREE.Vector3(targetScale, targetScale, targetScale), 0.14);

      node.curColor.lerp(node.tgtColor, 0.08);
      node.sphere.material.color.copy(node.curColor);
      node.sphere.material.emissive.copy(node.curColor);
      node.halo.material.color.copy(node.curColor);
      if (node.collar) {
        node.collar.material.color.copy(node.curColor);
        node.collar.rotation.z += 0.015 * state.speed;
      }

      // Update filament line from node to consensus core
      const posAttr = node.line.geometry.attributes.position;
      posAttr.setXYZ(0, node.curPos.x, node.curPos.y, node.curPos.z);
      posAttr.setXYZ(1, coreMesh.position.x, coreMesh.position.y, coreMesh.position.z);
      posAttr.needsUpdate = true;
      node.line.material.color.copy(node.curColor);
      node.line.material.opacity = isFocus ? 0.85 : 0.45;
    });

    renderer.render(scene, camera);

    // Project HTML node labels & axis pole markers cleanly
    const parent = renderer.domElement.parentElement;
    if (parent) {
      const w = parent.clientWidth;
      const h = parent.clientHeight;
      projectedItems.forEach((item) => {
        const el = document.getElementById(item.id);
        projectToScreen(item.localPos, el, w, h, 0, 42);
      });
      Object.values(modelNodes).forEach((node) => {
        projectToScreen(node.curPos, node.tagEl, w, h, -24, 58);
      });
    }
  }

  return { init, setMood, pulseInference, setComparison, setBenchmarks, resetToBenchmark, resize };
})();
