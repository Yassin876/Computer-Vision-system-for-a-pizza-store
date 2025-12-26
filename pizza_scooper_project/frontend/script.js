let ws;
let finalCount = 0;
let done = false;

function connectWS(){
    ws = new WebSocket("ws://localhost:8000/ws");
    ws.onopen = function(){
        console.log("WebSocket connected!");
    };
    ws.onmessage = function(event){
        try {
            let msg = JSON.parse(event.data);
            console.log("Received frame, violations:", msg.violations);
            document.getElementById("violations").innerText = msg.violations;
            let canvas = document.getElementById("overlay");
            let ctx = canvas.getContext("2d");
            let image = new window.Image();
            image.onload = function() {
                ctx.clearRect(0, 0, canvas.width, canvas.height);
                ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
            };
            image.onerror = function() {
                console.error("Error loading image");
            };
            image.src = "data:image/jpeg;base64," + msg.frame;
            finalCount = msg.violations;
            done = false;
            document.getElementById("doneMsg").style.display = "none";
        } catch(e) {
            console.error("Error parsing message:", e);
        }
    };
    ws.onerror = function(error){
        console.error("WebSocket error:", error);
    };
    ws.onclose = function(){
        console.log("WebSocket closed");
        document.getElementById("doneMsg").style.display = "block";
        document.getElementById("final_vio").innerText = finalCount;
    }
}
connectWS();

function processVideo(){
    let fileInput = document.getElementById("video_input");
    if(fileInput.files.length == 0){
        alert("اختر فيديو أولاً");
        return;
    }
    let file = fileInput.files[0];
    let formData = new FormData();
    formData.append("file", file);

    fetch("http://localhost:8000/upload_video", {
        method:"POST",
        body: formData
    });
}

