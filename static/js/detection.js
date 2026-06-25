const socket = io();

const video =
document.getElementById(
    "webcam"
);

const canvas =
document.getElementById(
    "canvas"
);

const context =
canvas.getContext(
    "2d"
);

const predictionEl =
document.getElementById(
    "prediction"
);

const handCountEl =
document.getElementById(
    "hand-count"
);

const cameraStatus =
document.getElementById(
    "camera-status"
);

const landmarkCanvas =
document.getElementById(
    "landmarkCanvas"
);

const landmarkCtx =
landmarkCanvas.getContext(
    "2d"
);

let currentMode =
"ALPHABET";

let sendingFrame =
false;


// =====================================
// CAMERA
// =====================================

navigator.mediaDevices
.getUserMedia({
    video: {
        width: 640,
        height: 480
    }
})
.then((stream)=>{

    video.srcObject =
    stream;

})
.catch(()=>{

    alert(
        "Camera not found"
    );

});


// =====================================
// MODE SWITCH
// =====================================

function setMode(mode){

    currentMode = mode;

    document
    .querySelectorAll(".mode-btn")
    .forEach(btn => {

        btn.classList.remove(
            "active"
        );

    });

    document
    .getElementById(
        "btn-" +
        mode.toLowerCase()
    )
    .classList.add(
        "active"
    );

    document
    .getElementById(
        "mode-status"
    )
    .innerText =
    "Active Mode : " +
    mode;

    predictionEl.innerText =
    "Waiting...";

    handCountEl.innerText =
    "0";

}


// =====================================
// SEND FRAME TO FLASK
// =====================================

setInterval(()=>{

    if(
        video.readyState !== 4
    ){
        return;
    }

    if(
        sendingFrame
    ){
        return;
    }

    sendingFrame = true;

    context.drawImage(
        video,
        0,
        0,
        640,
        480
    );

    const imageData =
    canvas.toDataURL(
        "image/jpeg",
        0.4
    );

    socket.emit(
        "image",
        {
            image:imageData,
            mode:currentMode
        }
    );

},120);


// =====================================
// RECEIVE RESULT
// =====================================

socket.on(
    "response",
    (data)=>{

        sendingFrame = false;

        predictionEl.innerText =
        data.prediction || "-";

        handCountEl.innerText =
        data.hands_detected || 0;

        if(
            data.hands_detected > 0
        ){

            cameraStatus.innerText =
            "Hand Detected";

        }else{

            cameraStatus.innerText =
            "No Hand";

        }

    }
);


// =====================================
// MEDIAPIPE LANDMARK
// =====================================

const hands =
new Hands({

    locateFile:(file)=>{

        return `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`;

    }

});

hands.setOptions({

    maxNumHands:1,

    modelComplexity:1,

    minDetectionConfidence:0.7,

    minTrackingConfidence:0.7

});

hands.onResults((results)=>{

    landmarkCanvas.width =
    video.videoWidth;

    landmarkCanvas.height =
    video.videoHeight;

    landmarkCtx.clearRect(
        0,
        0,
        landmarkCanvas.width,
        landmarkCanvas.height
    );

    if(
        results.multiHandLandmarks
    ){

        for(
            const landmarks
            of results.multiHandLandmarks
        ){

            drawConnectors(
                landmarkCtx,
                landmarks,
                HAND_CONNECTIONS,
                {
                    lineWidth: 4
                }
            );

            drawLandmarks(
                landmarkCtx,
                landmarks,
                {
                    radius: 4
                }
            );

        }

    }

});


// =====================================
// START MEDIAPIPE CAMERA
// =====================================

const camera =
new Camera(
    video,
    {

        onFrame:async()=>{

            await hands.send({
                image:video
            });

        },

        width:640,

        height:480

    }
);

camera.start();