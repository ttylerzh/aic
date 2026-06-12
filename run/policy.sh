export AIC_SERL_LEARNER_IP=localhost
export AIC_SERL_CHECKPOINT_PATH=data/checkpoints/task1_rlpd
export JAX_PLATFORMS=cpu

pixi run -e hilserl ros2 run aic_model aic_model \
    --ros-args -p use_sim_time:=true -p policy:=aic_serl.policies.HilSerlPolicy

# pixi run -e hilserl ros2 run aic_model aic_model \
#     --ros-args -p use_sim_time:=true \
#     -p policy:=aic_serl.policies.CheatCodeDemoRecorderPolicy \
#     -p demo_dir:=data/demos \
#     -p demo_exp_name:=task1
