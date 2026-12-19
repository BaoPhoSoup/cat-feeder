import io
from flask import Flask, Response
from picamera2 import Picamera2

cam = Picamera2()
cam.configure(cam.create_video_configuration(main={"size": (1280, 720)}))
cam.start()
app = Flask(__name__)


def frames():
    while True:
        buf = io.BytesIO()
        cam.capture_file(buf, format="jpeg")
        yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + buf.getvalue() + b"\r\n"


@app.route("/")
def feed():
    return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=f")


app.run(host="0.0.0.0", port=8000, threaded=True)
