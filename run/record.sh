pixi run -e hilserl ros2 run aic_model aic_model \
    --ros-args -p use_sim_time:=true \
    -p policy:=aic_serl.policies.CheatCodeDemoRecorderPolicy \
    -p demo_dir:=data/demos_0614 \
    -p demo_exp_name:=task1