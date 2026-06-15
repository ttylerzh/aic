PYTHONPATH=$PWD/aic_serl .pixi/envs/hilserl/bin/python -m aic_serl.demos.image_crop_preview \
  data/center_camera.png \
  --crop 250:850,300:900 \
  --output data/center_crop_preview.png