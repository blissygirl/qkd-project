# Optimization Engine Module


def optimize_parameters(qber, skr):
    if qber > 0.05:
        action = "Reduce Laser Intensity"
    elif skr < 800:
        action = "Adjust Detector Bias Voltage"
    else:
        action = "System Stable"

    return action
