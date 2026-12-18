/* script.js —— 皮肤病变图像分类前端逻辑：校验、预览、摄像头、调用 /predict、渲染结果 */
(function () {
  "use strict";

  const MAX_MB = 8;
  const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/bmp", "image/webp"];
  const ALLOWED_EXT = [".jpg", ".jpeg", ".png", ".bmp", ".webp"];

  const $ = (id) => document.getElementById(id);
  const el = {
    dropzone: $("dropzone"), fileInput: $("fileInput"), dropEmpty: $("dropEmpty"),
    previewWrap: $("previewWrap"), previewImg: $("previewImg"),
    chooseBtn: $("chooseBtn"), cameraBtn: $("cameraBtn"), resetBtn: $("resetBtn"),
    fileMeta: $("fileMeta"), metaName: $("metaName"), metaSize: $("metaSize"),
    metaType: $("metaType"), metaDim: $("metaDim"),
    clientError: $("clientError"), predictBtn: $("predictBtn"),
    stateIdle: $("stateIdle"), stateLoading: $("stateLoading"), stateError: $("stateError"),
    errorText: $("errorText"), retryBtn: $("retryBtn"), stateResult: $("stateResult"),
    lowConfBanner: $("lowConfBanner"), predCode: $("predCode"), predCn: $("predCn"),
    predEn: $("predEn"), predConf: $("predConf"), predLatency: $("predLatency"),
    predModel: $("predModel"), confBarFill: $("confBarFill"), top3List: $("top3List"),
    adviceText: $("adviceText"), disclaimerText: $("disclaimerText"),
    againBtn: $("againBtn"), pickAgainBtn: $("pickAgainBtn"),
    resultSource: $("resultSource"), statusPill: $("statusPill"), statusText: $("statusText"),
    versionPill: $("versionPill"),
    infoModelName: $("infoModelName"), infoArch: $("infoArch"), infoInput: $("infoInput"),
    infoParams: $("infoParams"), infoDevice: $("infoDevice"), infoValF1: $("infoValF1"),
    infoCkpt: $("infoCkpt"), classChips: $("classChips"), sampleGrid: $("sampleGrid"),
    cameraModal: $("cameraModal"), video: $("video"), captureBtn: $("captureBtn"),
    closeCamera: $("closeCamera"), cancelCamera: $("cancelCamera"), cameraHint: $("cameraHint"),
  };

  let selectedFile = null;
  let previewUrl = null;
  let predicting = false;
  let mediaStream = null;
  let modelInfo = null;

  /* ---------------- 工具函数 ---------------- */
  const fmtSize = (bytes) => {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / 1024 / 1024).toFixed(2) + " MB";
  };
  const extOf = (name) => {
    const i = name.lastIndexOf(".");
    return i >= 0 ? name.slice(i).toLowerCase() : "";
  };
  const showClientError = (msg) => {
    el.clientError.textContent = msg;
    el.clientError.classList.remove("hidden");
  };
  const clearClientError = () => el.clientError.classList.add("hidden");

  function setResultState(state) {
    el.stateIdle.classList.toggle("hidden", state !== "idle");
    el.stateLoading.classList.toggle("hidden", state !== "loading");
    el.stateError.classList.toggle("hidden", state !== "error");
    el.stateResult.classList.toggle("hidden", state !== "result");
  }

  /* ---------------- 初始化：模型状态与信息 ---------------- */
  async function initModel() {
    try {
      const [hRes, iRes] = await Promise.all([fetch("/health"), fetch("/model-info")]);
      if (!hRes.ok) throw new Error("health " + hRes.status);
      const h = await hRes.json();
      const info = await iRes.json();
      if (!info.success) throw new Error("model-info failed");
      modelInfo = info;
      el.statusPill.className = "pill pill-ok";
      el.statusText.textContent = "模型已加载 · 服务正常";
      el.versionPill.textContent = "版本 " + info.version;
      el.predModel.textContent = info.model_name + " " + info.version;
      el.infoModelName.textContent = info.model_name;
      el.infoArch.textContent = info.arch;
      el.infoInput.textContent = `3 × ${info.input_size} × ${info.input_size}`;
      el.infoParams.textContent = Number(info.params_total).toLocaleString();
      el.infoDevice.textContent = info.device;
      const vf1 = info.val_metrics && info.val_metrics.macro_f1;
      el.infoValF1.textContent = vf1 ? (vf1 * 100).toFixed(2) + "%" : "--";
      el.infoCkpt.textContent = info.checkpoint;
      el.disclaimerText.textContent = info.disclaimer || el.disclaimerText.textContent;
      el.classChips.innerHTML = info.classes.map(
        (c) => `<span class="chip"><b>${c.code}</b>${c.name_cn}</span>`
      ).join("");
      document.title = info.model_name + " · 皮肤病变图像分类系统";
    } catch (e) {
      el.statusPill.className = "pill pill-err";
      el.statusText.textContent = "后端服务不可用";
      el.versionPill.textContent = "版本 --";
      console.error(e);
    }
  }

  async function initSamples() {
    try {
      const res = await fetch("/api/samples");
      const data = await res.json();
      if (!data.success) return;
      el.sampleGrid.innerHTML = "";
      data.samples.forEach((s) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sample-item";
        btn.title = `点击预测：${s.class_code} ${s.class_name_cn}`;
        btn.innerHTML = `<img src="${s.url}" alt="${s.class_code}" loading="lazy"><span>${s.class_code}</span>`;
        btn.addEventListener("click", async () => {
          if (predicting) return;
          try {
            const blob = await (await fetch(s.url)).blob();
            const file = new File([blob], s.filename, { type: "image/jpeg" });
            await handleFile(file, true);
          } catch (e) {
            showClientError("样例图片加载失败：" + e.message);
          }
        });
        el.sampleGrid.appendChild(btn);
      });
    } catch (e) { console.error(e); }
  }

  /* ---------------- 文件校验与预览 ---------------- */
  function validateFile(file) {
    if (!file) return "未选择文件，请重新选择图片。";
    const ext = extOf(file.name);
    if (!ALLOWED_TYPES.includes(file.type) && !ALLOWED_EXT.includes(ext)) {
      return "文件类型不支持：仅支持 JPG / JPEG / PNG / BMP / WEBP 图片。";
    }
    if (file.size === 0) return "文件内容为空，请重新选择图片。";
    if (file.size > MAX_MB * 1024 * 1024) {
      return `图片过大（${fmtSize(file.size)}），单个文件不能超过 ${MAX_MB} MB，请压缩后重试。`;
    }
    return "";
  }

  function revokePreview() {
    if (previewUrl) { URL.revokeObjectURL(previewUrl); previewUrl = null; }
  }

  function setPreview(file) {
    revokePreview();
    previewUrl = URL.createObjectURL(file);
    el.previewImg.src = previewUrl;
    el.previewWrap.classList.remove("hidden");
    el.dropEmpty.classList.add("hidden");
    el.metaName.textContent = file.name;
    el.metaSize.textContent = fmtSize(file.size);
    el.metaType.textContent = file.type || extOf(file.name).replace(".", "").toUpperCase();
    el.metaDim.textContent = "读取中…";
    el.fileMeta.classList.remove("hidden");
    const img = new Image();
    img.onload = () => { el.metaDim.textContent = `${img.naturalWidth} × ${img.naturalHeight}`; };
    img.onerror = () => { el.metaDim.textContent = "--"; };
    img.src = previewUrl;
  }

  async function handleFile(file, autoPredict) {
    clearClientError();
    const err = validateFile(file);
    if (err) {
      showClientError(err);
      return;
    }
    selectedFile = file;
    setPreview(file);
    el.predictBtn.disabled = false;
    el.resetBtn.disabled = false;
    setResultState("idle");
    el.resultSource.textContent = "图片已就绪，等待预测";
    if (autoPredict) await predict();
  }

  function resetAll() {
    selectedFile = null;
    revokePreview();
    el.previewImg.removeAttribute("src");
    el.previewWrap.classList.add("hidden");
    el.dropEmpty.classList.remove("hidden");
    el.fileMeta.classList.add("hidden");
    el.predictBtn.disabled = true;
    el.resetBtn.disabled = true;
    el.fileInput.value = "";
    clearClientError();
    setResultState("idle");
    el.resultSource.textContent = "等待上传图片";
  }

  /* ---------------- 实时推理 ---------------- */
  async function predict() {
    if (!selectedFile || predicting) return;
    clearClientError();
    predicting = true;
    el.predictBtn.disabled = true;
    el.predictBtn.querySelector(".btn-text").textContent = "正在预测…";
    el.predictBtn.querySelector(".spinner").classList.remove("hidden");
    setResultState("loading");
    el.resultSource.textContent = "正在调用模型推理…";

    const fd = new FormData();
    fd.append("file", selectedFile, selectedFile.name);
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 30000);

    try {
      const res = await fetch("/predict", { method: "POST", body: fd, signal: controller.signal });
      const data = await res.json().catch(() => ({}));
      if (!res.ok || !data.success) {
        throw new Error(data.error || `服务返回异常（HTTP ${res.status}）`);
      }
      renderResult(data);
    } catch (e) {
      const msg = e.name === "AbortError" ? "请求超时，请检查后端服务后重试。" : (e.message || "网络异常，预测失败。");
      el.errorText.textContent = msg;
      setResultState("error");
      el.resultSource.textContent = "预测失败";
    } finally {
      clearTimeout(timer);
      predicting = false;
      el.predictBtn.disabled = !selectedFile;
      el.predictBtn.querySelector(".btn-text").textContent = "再次预测";
      el.predictBtn.querySelector(".spinner").classList.add("hidden");
    }
  }

  function renderResult(d) {
    el.predCode.textContent = d.prediction;
    el.predCn.textContent = d.name_cn;
    el.predEn.textContent = d.name_en;
    const confPct = (d.confidence * 100).toFixed(1);
    el.predConf.textContent = confPct + "%";
    el.predLatency.textContent = d.latency_ms.toFixed(1) + " ms";
    el.predModel.textContent = `${d.model_name} ${d.model_version}`;
    el.confBarFill.style.width = Math.max(2, d.confidence * 100) + "%";
    el.adviceText.textContent = d.advice;
    el.lowConfBanner.classList.toggle("hidden", !d.low_confidence);

    const top = d.top3 || [];
    el.top3List.innerHTML = top.map((t, i) => `
      <div class="top3-row ${i === 0 ? "first" : ""}">
        <div class="top3-name"><b>${t.class}</b><br><small>${t.name_cn.split(" /")[0]}</small></div>
        <div class="top3-track"><div class="top3-fill" style="width:${Math.max(1, t.score * 100)}%"></div></div>
        <div class="top3-score">${(t.score * 100).toFixed(1)}%</div>
      </div>`).join("");

    el.resultSource.textContent = `模型 ${d.model_name} ${d.model_version} · 输入 ${d.input_size}×${d.input_size}`;
    setResultState("result");
  }

  /* ---------------- 摄像头 ---------------- */
  async function openCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showClientError("当前浏览器或环境不支持摄像头调用，请改用上传图片。");
      return;
    }
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" }, audio: false });
      el.video.srcObject = mediaStream;
      el.cameraModal.classList.remove("hidden");
      el.cameraHint.textContent = "请将皮肤病变区域置于画面中央，保持光线充足、对焦清晰。";
    } catch (e) {
      showClientError("无法打开摄像头（" + (e.name || e.message) + "），请检查设备权限后重试，或改用上传图片。");
    }
  }

  function closeCamera() {
    if (mediaStream) {
      mediaStream.getTracks().forEach((t) => t.stop());
      mediaStream = null;
    }
    el.video.srcObject = null;
    el.cameraModal.classList.add("hidden");
  }

  function capturePhoto() {
    if (!el.video.videoWidth) {
      el.cameraHint.textContent = "摄像头画面尚未就绪，请稍候再试。";
      return;
    }
    const canvas = document.createElement("canvas");
    canvas.width = el.video.videoWidth;
    canvas.height = el.video.videoHeight;
    canvas.getContext("2d").drawImage(el.video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(async (blob) => {
      if (!blob) return;
      const file = new File([blob], `camera_${Date.now()}.jpg`, { type: "image/jpeg" });
      closeCamera();
      await handleFile(file, true);
    }, "image/jpeg", 0.92);
  }

  /* ---------------- 事件绑定 ---------------- */
  el.chooseBtn.addEventListener("click", (e) => { e.stopPropagation(); el.fileInput.click(); });
  el.dropzone.addEventListener("click", () => el.fileInput.click());
  el.dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); el.fileInput.click(); }
  });
  el.fileInput.addEventListener("change", (e) => {
    const f = e.target.files && e.target.files[0];
    if (f) handleFile(f, false);
  });
  ["dragenter", "dragover"].forEach((ev) =>
    el.dropzone.addEventListener(ev, (e) => { e.preventDefault(); el.dropzone.classList.add("dragover"); })
  );
  ["dragleave", "drop"].forEach((ev) =>
    el.dropzone.addEventListener(ev, (e) => { e.preventDefault(); el.dropzone.classList.remove("dragover"); })
  );
  el.dropzone.addEventListener("drop", (e) => {
    const f = e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) handleFile(f, false);
  });

  el.predictBtn.addEventListener("click", predict);
  el.againBtn.addEventListener("click", predict);
  el.retryBtn.addEventListener("click", predict);
  el.resetBtn.addEventListener("click", resetAll);
  el.pickAgainBtn.addEventListener("click", () => { resetAll(); el.fileInput.click(); });

  el.cameraBtn.addEventListener("click", openCamera);
  el.captureBtn.addEventListener("click", capturePhoto);
  el.closeCamera.addEventListener("click", closeCamera);
  el.cancelCamera.addEventListener("click", closeCamera);
  el.cameraModal.addEventListener("click", (e) => { if (e.target === el.cameraModal) closeCamera(); });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !el.cameraModal.classList.contains("hidden")) closeCamera();
  });

  /* ---------------- 启动 ---------------- */
  initModel();
  initSamples();
})();
