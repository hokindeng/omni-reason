"""Frozen Task 48 prompt rules. All text is non-clinical movement guidance."""

EXERCISES = (
    "arm_circle", "forward_lunge", "hip_abduction", "shoulder_abduction",
    "squat", "high_knee_raise", "leg_extension",
    "shoulder_external_rotation", "shoulder_flexion", "side_step_squat",
)
SUBJECTS = tuple(f"p{i}" for i in range(7))

# (feature, statistic, direction, threshold, instruction)
EXECCHECK_RULES = {
    "arm_circle": ([
        ("elbow_straightness", "p05", "target-input", 2.0,
         "Throughout the arm circles, keep both elbows straighter so the arms stay extended instead of bending through the circle."),
    ], "Trace the complete circle smoothly, then return under control."),
    "forward_lunge": ([
        ("right_knee_angle", "p05", "target-input", 8.0,
         "At the bottom of the forward lunge, keep the front knee bent at approximately a right angle instead of folding it into the sharper bend shown in the input."),
    ], "Reverse the motion along the same path under control."),
    "hip_abduction": ([
        ("torso_lateral_abs", "p95", "input-target", 5.0,
         "As the working leg moves outward, keep the pelvis and torso more upright instead of leaning away for compensation."),
        ("left_ankle_lateral", "p95", "target-input", 0.04,
         "Move the working leg farther outward from the hip while the standing side stays stable."),
    ], "Lower the working leg under control."),
    "shoulder_abduction": ([
        ("hand_height_asymmetry", "p95", "input-target", 0.05,
         "During the lift, raise the right and left arms to matching heights instead of leaving one arm lower."),
        ("head_lateral_abs", "p95", "input-target", 3.0,
         "Keep the head centered instead of tilting for compensation."),
    ], "Lower both arms together under control."),
    "squat": ([
        ("knee_width_ratio", "p05", "target-input", 0.08,
         "During the descent and bottom of the squat, move both knees outward so they track over the feet instead of collapsing inward."),
        ("knee_flexion", "p05", "input-target", 8.0,
         "Bend the hips and knees farther to reach the target's deeper bottom position."),
    ], "Keep the corrected knee path as you return to standing."),
    "high_knee_raise": ([
        ("knee_lift", "p95", "target-input", 0.05,
         "During the lifting half of the repetition, drive the working thigh higher until the knee approaches hip height instead of stopping below the pelvis."),
        ("torso_forward", "p95", "input-target", 3.0,
         "Keep the chest more upright instead of pitching forward during the lift."),
    ], "Lower the foot under control."),
    "leg_extension": ([
        ("torso_forward", "p95", "input-target", 3.0,
         "As the working leg moves backward, keep the chest stacked over the pelvis instead of hinging the torso forward."),
    ], "Move the leg back and return without losing the stacked posture."),
    "shoulder_external_rotation": ([
        ("elbow_height_gap", "median", "target-input", 0.015,
         "Keep the working elbow tucked beside the torso instead of lifting the elbow and upper arm toward the shoulder."),
        ("forearm_lateral", "range", "target-input", 0.015,
         "During the outward phase, rotate the forearm farther away from the abdomen along a low arc."),
        ("elbow_bend_error", "median", "input-target", 5.0,
         "Keep the elbow bent closer to a right angle throughout the repetition."),
    ], "Return along the same controlled path."),
    "shoulder_flexion": ([
        ("elbow_straightness", "p05", "target-input", 7.0,
         "From the middle of the lift through the overhead position, keep both elbows straighter instead of bending and flaring the arms."),
        ("hand_height_asymmetry", "p95", "input-target", 0.035,
         "Move the two arms at matching heights instead of letting one hand lead the other."),
        ("hand_height", "p95", "target-input", 0.04,
         "Raise the hands farther overhead so the arms finish closer to the ears."),
    ], "Lower both arms together under control."),
    "side_step_squat": ([
        ("step_width", "p95", "target-input", 0.04,
         "After stepping sideways, place the foot farther out to create a wider base instead of making only a narrow lateral shift."),
        ("knee_flexion", "p05", "input-target", 8.0,
         "Bend the stepped-side knee and hip farther to reach a lower lateral squat."),
        ("torso_lateral_abs", "p95", "input-target", 3.0,
         "Keep the chest more upright over the pelvis instead of folding over the working leg."),
    ], "Return to center under control."),
}

# The first rule is the primary rule. For the three *_ANY exercises, either of
# the first two is primary; all other exercises require the first rule.
PRIMARY_ANY = {"shoulder_external_rotation", "shoulder_flexion", "side_step_squat"}

REHAB_EXERCISE = {
    1: "arm abduction", 2: "V-to-W arm movement", 3: "table push-up",
    4: "standing leg abduction", 5: "leg lunge", 6: "squat",
}
