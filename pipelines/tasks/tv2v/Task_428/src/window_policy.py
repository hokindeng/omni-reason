"""Pure definition of resets visible inside an 81-observation clip."""

def reset_inside_window(observation_index: int, window_start: int, first: bool) -> bool:
    if type(observation_index) is not int or type(window_start) is not int or min(observation_index,window_start)<0:
        raise ValueError('Indices must be nonnegative integers')
    # The first observation can be the initial state of an episode. A reset
    # transition is visible only when it separates two observations in the clip.
    return bool(first) and window_start < observation_index < window_start+81
