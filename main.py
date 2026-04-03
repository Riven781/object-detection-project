
from wykrywanie_obiektów_finished import ssd_parser
from wykrywanie_obiektów_finished import SSD


if __name__ == "__main__":
  parser = ssd_parser()

  args = parser.parse_args([
      "--restore-weights=ResNet56v2-4layer-extra_anchors-drinks-200.weights.h5"
  ])


  ssd=SSD(args)

  ssd.restore_weights()

  ssd.evaluate(image_file='0010050.jpg')
