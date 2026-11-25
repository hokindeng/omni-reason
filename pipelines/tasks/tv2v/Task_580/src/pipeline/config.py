TASK_ID = 'Task_580'
TASK_NAME = 'robot_rgb_to_publisher_depth_video'
PIPELINE_NAME = TASK_ID + '_' + TASK_NAME + '_data-pipeline'
VERSION = '1.0.1'
PROMPT = ('Convert this RGB video of a Panda robot into the publisher-style grayscale '
          'depth-appearance video of the same scene. Use the publisher\'s observed '
          'polarity: within each frame, nearer visible surfaces are darker and farther '
          'visible surfaces are lighter; gray values express depth ordering, not metric '
          'distance. Preserve the viewpoint, objects, motion, frame order, timing, '
          'continuous gray levels, and native soft/noisy boundaries and invalid/background '
          'values. This is a continuous depth map, not a binary foreground mask. Do not '
          'threshold, sharpen, recolor, normalize per frame, or add annotations.')
RAW_PREFIX = 's3://__OMNI_TV2V_BUCKET__/raw/taxonomy/' + PIPELINE_NAME + '/publisher/zenodo-6337847/'
FILES = {'input_video.mp4', 'target_video.mp4', 'prompt.txt', 'metadata.json'}
