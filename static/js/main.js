// ================================================================
// main.js
// Menangani preview gambar, submit form via AJAX (fetch),
// dan menampilkan hasil prediksi dari endpoint /predict
// ================================================================

const fileInput = document.getElementById("fileInput");
const previewContainer = document.getElementById("previewContainer");
const imagePreview = document.getElementById("imagePreview");
const uploadForm = document.getElementById("uploadForm");
const resultBox = document.getElementById("resultBox");
const errorBox = document.getElementById("errorBox");
const predictBtn = document.getElementById("predictBtn");
const btnText = document.getElementById("btnText");
const btnSpinner = document.getElementById("btnSpinner");

// Tampilkan preview gambar saat file dipilih
fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  if (!file) {
    previewContainer.style.display = "none";
    return;
  }
  const reader = new FileReader();
  reader.onload = (e) => {
    imagePreview.src = e.target.result;
    previewContainer.style.display = "block";
  };
  reader.readAsDataURL(file);

  // reset tampilan hasil/error setiap kali pilih gambar baru
  resultBox.style.display = "none";
  errorBox.style.display = "none";
});

// Submit form via fetch ke endpoint /predict
uploadForm.addEventListener("submit", async (e) => {
  e.preventDefault();

  const file = fileInput.files[0];
  if (!file) return;

  const formData = new FormData();
  formData.append("file", file);

  setLoading(true);
  resultBox.style.display = "none";
  errorBox.style.display = "none";

  try {
    const response = await fetch("/predict", {
      method: "POST",
      body: formData
    });
    const data = await response.json();

    if (data.success) {
      renderResult(data);
    } else {
      showError(data.message || "Prediksi gagal, silakan coba lagi.");
    }
  } catch (err) {
    showError("Tidak dapat terhubung ke server. Pastikan Flask sedang berjalan.");
  } finally {
    setLoading(false);
  }
});

function setLoading(isLoading) {
  predictBtn.disabled = isLoading;
  btnSpinner.style.display = isLoading ? "inline-block" : "none";
  btnText.innerHTML = isLoading
    ? '<i class="bi bi-hourglass-split"></i> Memproses...'
    : '<i class="bi bi-magic"></i> Prediksi Sekarang';
}

function showError(message) {
  errorBox.textContent = message;
  errorBox.style.display = "block";
}

function renderResult(data) {
  const cssClass = data.prediction === "mango" ? "mango" : "jackfruit";
  const icon = data.prediction === "mango" ? "bi-tree" : "bi-flower1";

  let probsHtml = "";
  if (data.all_probabilities) {
    for (const [label, prob] of Object.entries(data.all_probabilities)) {
      probsHtml += `
        <div class="prob-row">
          <span>${capitalize(label)}</span>
          <span>${prob}%</span>
        </div>`;
    }
  }

  resultBox.innerHTML = `
    <div class="result-card ${cssClass}">
      <div class="d-flex align-items-center mb-2">
        <i class="bi ${icon} me-2" style="font-size:1.8rem;"></i>
        <h4 class="mb-0 fw-bold">${data.prediction_label}</h4>
      </div>
      <p class="mb-1">Tingkat Keyakinan (Confidence Score):</p>
      <div class="d-flex justify-content-between">
        <strong>${data.confidence}%</strong>
      </div>
      <div class="confidence-bar">
        <div class="confidence-bar-fill" style="width:${data.confidence}%;"></div>
      </div>
      <hr class="border-light opacity-50">
      <p class="mb-1 small opacity-75">Rincian probabilitas semua kelas:</p>
      ${probsHtml}
    </div>
  `;
  resultBox.style.display = "block";
  resultBox.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function capitalize(str) {
  return str.charAt(0).toUpperCase() + str.slice(1);
}
