/* ============================================================
   AI Guard — Main JavaScript
   ============================================================ */

document.addEventListener("DOMContentLoaded", () => {
  // ===================== DOM REFERENCES =====================
  const form = document.getElementById("predictForm");
  const textInput = document.getElementById("textInput");
  const charCount = document.getElementById("charCount");
  const imageInput = document.getElementById("imageInput");
  const uploadZone = document.getElementById("uploadZone");
  const uploadContent = document.getElementById("uploadContent");
  const uploadPreview = document.getElementById("uploadPreview");
  const previewImg = document.getElementById("previewImg");
  const removeImageBtn = document.getElementById("removeImage");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const btnLoader = document.getElementById("btnLoader");
  const resultPlaceholder = document.getElementById("resultPlaceholder");
  const resultContent = document.getElementById("resultContent");
  const themeToggle = document.getElementById("themeToggle");

  // Result elements
  const verdict = document.getElementById("verdict");
  const verdictIcon = document.getElementById("verdictIcon");
  const verdictLabel = document.getElementById("verdictLabel");
  const verdictConf = document.getElementById("verdictConf");
  const realValue = document.getElementById("realValue");
  const fakeValue = document.getElementById("fakeValue");
  const realBar = document.getElementById("realBar");
  const fakeBar = document.getElementById("fakeBar");
  const detailModalities = document.getElementById("detailModalities");
  const detailConfidence = document.getElementById("detailConfidence");
  const resultImage = document.getElementById("resultImage");
  const resultImgPreview = document.getElementById("resultImgPreview");
  const detailRawSigmoid = document.getElementById("detailRawSigmoid");
  const historyList = document.getElementById("historyList");
  const historyEmpty = document.getElementById("historyEmpty");
  const textOnlyWarning = document.getElementById("textOnlyWarning");

  // ===================== THEME TOGGLE =====================
  const savedTheme = localStorage.getItem("aiguard-theme") || "dark";
  document.documentElement.setAttribute("data-theme", savedTheme);

  themeToggle.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme");
    const next = current === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("aiguard-theme", next);
    lucide.createIcons();
  });

  // ===================== CHARACTER COUNT =====================
  textInput.addEventListener("input", () => {
    const len = textInput.value.length;
    charCount.textContent = `${len} / 300 caractères`;
  });

  // ===================== IMAGE UPLOAD =====================
  // Click to browse
  uploadZone.addEventListener("click", (e) => {
    if (e.target === removeImageBtn || removeImageBtn.contains(e.target))
      return;
    imageInput.click();
  });

  // Drag & drop
  uploadZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    uploadZone.classList.add("upload-zone--dragover");
  });

  uploadZone.addEventListener("dragleave", () => {
    uploadZone.classList.remove("upload-zone--dragover");
  });

  uploadZone.addEventListener("drop", (e) => {
    e.preventDefault();
    uploadZone.classList.remove("upload-zone--dragover");
    if (e.dataTransfer.files.length) {
      imageInput.files = e.dataTransfer.files;
      showPreview(e.dataTransfer.files[0]);
    }
  });

  imageInput.addEventListener("change", () => {
    if (imageInput.files.length) {
      showPreview(imageInput.files[0]);
    }
  });

  function showPreview(file) {
    const reader = new FileReader();
    reader.onload = (e) => {
      previewImg.src = e.target.result;
      uploadContent.style.display = "none";
      uploadPreview.style.display = "block";
    };
    reader.readAsDataURL(file);
  }

  removeImageBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    imageInput.value = "";
    previewImg.src = "";
    uploadContent.style.display = "flex";
    uploadPreview.style.display = "none";
    // Clear any test-image blob
    window._testImageBlob = null;
  });

  // ===================== QUICK EXAMPLES =====================
  document.querySelectorAll(".examples__btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      textInput.value = btn.getAttribute("data-text");
      textInput.dispatchEvent(new Event("input"));

      const imgUrl = btn.getAttribute("data-image");
      if (imgUrl) {
        try {
          const resp = await fetch(imgUrl);
          const blob = await resp.blob();
          window._testImageBlob = blob;
          // Show preview
          previewImg.src = URL.createObjectURL(blob);
          uploadContent.style.display = "none";
          uploadPreview.style.display = "block";
          // Clear file input so blob takes precedence
          imageInput.value = "";
        } catch {
          window._testImageBlob = null;
        }
      }
      textInput.focus();
    });
  });

  // ===================== FORM SUBMIT =====================
  form.addEventListener("submit", async (e) => {
    e.preventDefault();

    const text = textInput.value.trim();
    if (!text) {
      textInput.focus();
      return;
    }

    // Show loader
    setLoading(true);

    const formData = new FormData();
    formData.append("text", text);

    if (imageInput.files.length) {
      formData.append("image", imageInput.files[0]);
    } else if (window._testImageBlob) {
      formData.append("image", window._testImageBlob, "example.jpg");
    }

    try {
      const response = await fetch("/predict", {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (data.error) {
        showError(data.error);
        return;
      }

      showResult(data);
    } catch (err) {
      showError(
        "Erreur de connexion au serveur. Vérifiez que le serveur est en marche.",
      );
      console.error(err);
    } finally {
      setLoading(false);
    }
  });

  // ===================== DISPLAY RESULTS =====================
  function showResult(data) {
    resultPlaceholder.style.display = "none";
    resultContent.style.display = "block";

    const isReal = data.label === "REAL";
    const isUncertain = data.label === "UNCERTAIN";
    const hasImage = imageInput.files.length > 0 || !!window._testImageBlob;
    const textOnly = data.text_only === true || !hasImage;

    // Show text-only warning when no image was provided
    if (textOnly) {
      textOnlyWarning.style.display = "flex";
      // Stronger message when the model is uncertain due to text-only
      if (isUncertain) {
        textOnlyWarning.innerHTML =
          '<i data-lucide="alert-circle"></i>' +
          "<span>Analyse en mode <strong>texte seul</strong> — le mod\u00e8le " +
          "ne peut pas trancher sans image. <strong>Ajoutez une image</strong> " +
          "pour obtenir un verdict fiable.</span>";
      } else {
        textOnlyWarning.innerHTML =
          '<i data-lucide="alert-circle"></i>' +
          "<span>Analyse en mode <strong>texte seul</strong>. Ajoutez une image " +
          "pour am\u00e9liorer la pr\u00e9cision du mod\u00e8le multimodal.</span>";
      }
      lucide.createIcons();
    } else {
      textOnlyWarning.style.display = "none";
    }

    // Verdict — 3 states: real, uncertain, fake
    let verdictClass, iconSvg, labelText;

    if (isReal) {
      verdictClass = "real";
      iconSvg =
        '<svg xmlns="http://www.w3.org/2000/svg" width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>';
      labelText = "CONTENU AUTHENTIQUE";
    } else if (isUncertain) {
      verdictClass = "uncertain";
      iconSvg =
        '<svg xmlns="http://www.w3.org/2000/svg" width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>';
      labelText = "RÉSULTAT INCERTAIN";
    } else {
      verdictClass = "fake";
      iconSvg =
        '<svg xmlns="http://www.w3.org/2000/svg" width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>';
      labelText = "CONTENU MANIPULÉ";
    }

    verdict.className = `verdict verdict--${verdictClass}`;
    verdictIcon.innerHTML = iconSvg;
    verdictLabel.textContent = labelText;
    verdictConf.textContent = `Confiance : ${data.confidence.toFixed(1)}%`;

    // Bars
    realValue.textContent = `${data.real_prob}%`;
    fakeValue.textContent = `${data.fake_prob}%`;

    // Animate bars
    setTimeout(() => {
      realBar.style.width = `${data.real_prob}%`;
      fakeBar.style.width = `${data.fake_prob}%`;
    }, 100);

    // Details
    detailModalities.textContent = hasImage ? "Texte + Image" : "Texte seul";
    detailConfidence.textContent = `${data.confidence.toFixed(1)}%`;
    detailRawSigmoid.textContent =
      data.raw_sigmoid !== undefined ? data.raw_sigmoid.toFixed(4) : "—";

    // Result image
    if (data.image_url) {
      resultImage.style.display = "block";
      resultImgPreview.src = data.image_url;
    } else {
      resultImage.style.display = "none";
    }

    // Append to history panel
    addHistoryEntry(data, textInput.value.trim(), hasImage);

    // Scroll to result card
    document.getElementById("resultCard").scrollIntoView({
      behavior: "smooth",
      block: "start",
    });
  }

  function showError(message) {
    resultPlaceholder.style.display = "none";
    resultContent.style.display = "block";

    verdict.className = "verdict verdict--fake";
    verdictIcon.innerHTML =
      '<svg xmlns="http://www.w3.org/2000/svg" width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/></svg>';
    verdictLabel.textContent = "ERREUR";
    verdictConf.textContent = message;

    realBar.style.width = "0%";
    fakeBar.style.width = "0%";
    realValue.textContent = "—";
    fakeValue.textContent = "—";
    detailModalities.textContent = "—";
    detailConfidence.textContent = "—";
    resultImage.style.display = "none";
  }

  function setLoading(loading) {
    analyzeBtn.disabled = loading;
    btnLoader.style.display = loading ? "flex" : "none";
    analyzeBtn.querySelector("span").style.visibility = loading
      ? "hidden"
      : "visible";
    analyzeBtn.querySelector(":scope > svg").style.visibility = loading
      ? "hidden"
      : "visible";
  }

  // ===================== SMOOTH SCROLL NAV =====================
  document.querySelectorAll(".navbar__link").forEach((link) => {
    link.addEventListener("click", function () {
      document
        .querySelectorAll(".navbar__link")
        .forEach((l) => l.classList.remove("navbar__link--active"));
      this.classList.add("navbar__link--active");
    });
  });

  // ===================== HISTORY PANEL =====================
  function addHistoryEntry(data, text, hasImage) {
    if (historyEmpty) historyEmpty.style.display = "none";

    const lbl = data.label; // REAL, FAKE, or UNCERTAIN
    const colorKey =
      lbl === "REAL" ? "real" : lbl === "FAKE" ? "fake" : "uncertain";
    const time = new Date().toLocaleTimeString("fr-FR", {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });

    const entry = document.createElement("div");
    entry.className = `history-entry history-entry--${colorKey}`;
    entry.innerHTML = `
      <div class="history-entry__badge history-entry__badge--${colorKey}">
        ${lbl}
      </div>
      <div class="history-entry__body">
        <p class="history-entry__text">${text.length > 100 ? text.slice(0, 100) + "\u2026" : text}</p>
        <div class="history-entry__meta">
          <span>${time}</span>
          <span>${hasImage ? "Texte + Image" : "Texte seul"}</span>
          <span>Confiance : ${data.confidence.toFixed(1)}%</span>
        </div>
      </div>
    `;

    // Prepend (newest first)
    historyList.insertBefore(entry, historyList.firstChild);
    lucide.createIcons();
  }
});
