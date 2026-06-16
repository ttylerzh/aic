export AIC_SERL_LEARNER_IP=localhost
export AIC_SERL_CHECKPOINT_PATH=data/checkpoints/task1_rlpd_xyz3_pretrained
export AIC_SERL_USE_CHEATCODE_APPROACH=1
export AIC_SERL_APPROACH_STEPS=100
export AIC_SERL_APPROACH_CONTROL_HZ=20
export AIC_SERL_APPROACH_INITIAL_Z_OFFSET=0.2
export JAX_PLATFORMS=cpu

pixi run -e hilserl ros2 run aic_model aic_model \
    --ros-args -p use_sim_time:=true -p policy:=aic_serl.policies.HilSerlPolicy
