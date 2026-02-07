async function analyzeImage() {
  const input = document.getElementById("imageInput");
  const resultDiv = document.getElementById("result");

  if (!input.files.length) {
    alert("Please upload an image.");
    return;
  }

  const file = input.files[0];
  const formData = new FormData();
  formData.append("file", file);

  // Preview image
  const preview = document.getElementById("preview");
  preview.innerHTML = "";
  const img = document.createElement("img");
  img.src = URL.createObjectURL(file);
  preview.appendChild(img);

  try {
    const response = await fetch("/analyze", {
      method: "POST",
      body: formData
    });

    const data = await response.json();

    document.getElementById("riskLevel").innerText = data.risk_level;
    document.getElementById("riskScore").innerText = data.risk_score;

    document.getElementById("redness").innerText = data.features.redness;
    document.getElementById("vessels").innerText = data.features.vessel_density;
    document.getElementById("symmetry").innerText = data.features.pupil_asymmetry;

    resultDiv.classList.remove("hidden");
  } catch (err) {
    alert("Error analyzing image.");
    console.error(err);
  }
}
