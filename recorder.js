let mediaRecorder;
let audioChunks = [];

const recordBtn = document.getElementById("recordBtn");
const stopBtn = document.getElementById("stopBtn");
const status = document.getElementById("status");
const resultDiv = document.getElementById("result");

recordBtn.onclick = async () => {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    mediaRecorder = new MediaRecorder(stream);

    mediaRecorder.start();
    audioChunks = [];

    mediaRecorder.ondataavailable = e => audioChunks.push(e.data);

    recordBtn.disabled = true;
    stopBtn.disabled = false;
    status.innerText = "Recording...";
};

stopBtn.onclick = async () => {
    mediaRecorder.stop();

    mediaRecorder.onstop = async () => {
        const audioBlob = new Blob(audioChunks, { type: "audio/wav" });
        const formData = new FormData();
        formData.append("audio", audioBlob, "speech.wav");

        status.innerText = "Analyzing...";
        recordBtn.disabled = false;
        stopBtn.disabled = true;

        const response = await fetch("/analyze", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        resultDiv.innerHTML = `
            <h3>Confidence Score: ${data.confidence}%</h3>
            <h4>Suggestions:</h4>
            <ul>${data.suggestions.map(s => `<li>${s}</li>`).join("")}</ul>
        `;
        status.innerText = "Done";
    };
};
