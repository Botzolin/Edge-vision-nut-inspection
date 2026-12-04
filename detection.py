from pathlib import Path

import cv2
import numpy as np
from libcamera import Transform, controls
from picamera2 import Picamera2
from hailo_platform import (
    HEF, VDevice, ConfigureParams, HailoStreamInterface,
    FormatType, InferVStreams, InputVStreamParams, OutputVStreamParams,
)

PRAG = 0.08
MODEL = Path(__file__).with_name("nuts_heads_clean.hef")
RETEA = "nuts_heads_clean/"
IESIRI = [(8, "conv43", "conv47"), (16, "conv54", "conv57"), (32, "conv64", "conv67")]
BINURI = np.arange(16, dtype=np.float32)


def detecteaza(iesiri):
    casete, scoruri = [], []
    scor_maxim = 0.0

    for pas, nume_casete, nume_scoruri in IESIRI:
        scor = iesiri[RETEA + nume_scoruri][0, :, :, 0]
        scor_maxim = max(scor_maxim, float(scor.max()))
        randuri, coloane = np.where(scor > PRAG)
        valori = iesiri[RETEA + nume_casete][0, randuri, coloane].reshape(-1, 4, 16)

        # Modelul codifică fiecare dintre cele patru laturi în 16 valori.
        ponderi = np.exp(valori - valori.max(axis=2, keepdims=True))
        distante = (ponderi @ BINURI) / ponderi.sum(axis=2)

        for r, c, (stanga, sus, dreapta, jos) in zip(randuri, coloane, distante):
            x, y = c + 0.5, r + 0.5
            x1, x2 = np.clip([(x - stanga) * pas, (x + dreapta) * pas], 0, 639)
            # Cei 140 de pixeli provin din banda adăugată deasupra imaginii.
            y1, y2 = np.clip([(y - sus) * pas - 140, (y + jos) * pas - 140], 0, 359)
            x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
            if x2 > x1 and y2 > y1:
                casete.append([x1, y1, x2 - x1, y2 - y1])
                scoruri.append(float(scor[r, c]))

    indici = cv2.dnn.NMSBoxes(casete, scoruri, PRAG, 0.45) if casete else []
    return [casete[i] for i in np.asarray(indici, dtype=int).ravel()], scor_maxim


hef = HEF(str(MODEL))
intrare = hef.get_input_vstream_infos()[0].name

with VDevice() as dispozitiv, Picamera2() as camera:
    configurare = ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe)
    grup = dispozitiv.configure(hef, configurare)[0]
    param_in = InputVStreamParams.make_from_network_group(
        grup, quantized=False, format_type=FormatType.FLOAT32
    )
    param_out = OutputVStreamParams.make_from_network_group(
        grup, quantized=False, format_type=FormatType.FLOAT32
    )

    camera.configure(camera.create_video_configuration(
        main={"size": (640, 360), "format": "BGR888"},
        transform=Transform(hflip=True, vflip=True),
    ))
    camera.set_controls({"AfMode": controls.AfModeEnum.Continuous})

    with InferVStreams(grup, param_in, param_out) as pipeline, grup.activate():
        camera.start()
        try:
            while True:
                rgb = camera.capture_array()
                imagine = cv2.copyMakeBorder(rgb, 140, 140, 0, 0, cv2.BORDER_CONSTANT)
                iesiri = pipeline.infer({intrare: imagine[None].astype(np.float32) / 255.0})
                casete, scor = detecteaza(iesiri)

                cadru = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                trece = len(casete) == 4
                verdict = "PASS" if trece else "FAIL"
                culoare = (0, 220, 0) if trece else (0, 0, 255)

                for x, y, w, h in casete:
                    cv2.rectangle(cadru, (x, y), (x + w, y + h), culoare, 2)

                text = f"{verdict} | Piulite: {len(casete)} | Scor max: {scor:.2f}"
                cv2.putText(cadru, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, culoare, 2)
                cv2.imshow("Inspectie piulite", cadru)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            camera.stop()
            cv2.destroyAllWindows()