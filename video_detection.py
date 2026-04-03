import cv2
from wykrywanie_obiektów_finished import ssd_parser
from wykrywanie_obiektów_finished import SSD
import numpy as np

parser = ssd_parser()

args = parser.parse_args([
    "--restore-weights=ResNet56v2-4layer-extra_anchors-drinks-200.weights.h5"
])

ssd = SSD(args)

ssd.restore_weights()


# tworzymy obiekt kamery, parametr 0 oznacza, że chcemy użyć domyślnej kamery (zazwyczaj wbudowanej w laptopie)
cap = cv2.VideoCapture(0)  # można też użyć "0" dla kamery, ale tutaj używamy pliku wideo
#r"C:\Users\pawwo\Downloads\wykrywanie_obiektow\example.mp4"

while True:
  # ret - informacja o tym, czy odczyt się powiódł (True/False)
  # frame - odczytana klatka z kamery (obraz) w postaci macierzy NumPy, format BGR
  ret, frame = cap.read()  # odczytujemy klatkę z kamery
  frame_resized = cv2.resize(frame, (640, 480))
  frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
  frame_input = frame_rgb.astype(np.float32) / 255.0
  class_names, rects = ssd.evaluate(image=frame_input)

  for (x, y, w, h), label in zip(rects, class_names):
    x, y, w, h = int(x), int(y), int(w), int(h)
 
    cv2.rectangle(frame_input, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.putText(frame_input, label, (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 0), 2)
  frame_input = cv2.cvtColor(frame_input, cv2.COLOR_RGB2BGR)
  cv2.imshow('Kamera', frame_input)  # wyświetlamy klatkę w oknie o nazwie 'Kamera'
  # cv2.waitKey(1) – czeka 1 milisekundę na naciśnięcie klawisza.
  if cv2.waitKey(1) & 0xFF == ord('q'):  # czekamy na naciśnięcie klawisza 'q' (1 ms)
    break  # jeśli 'q' jest naciśnięte, przerywamy pętlę

cap.release()  # zwalniamy zasoby kamery
cv2.destroyAllWindows()  # zamykamy wszystkie okna OpenCV
