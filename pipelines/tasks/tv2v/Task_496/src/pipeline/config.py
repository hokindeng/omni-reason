"""Frozen Task_496 source and continuation contract."""
TASK_ID = 'Task_496'
TASK_NAME = 'locomotion_rgb_history_to_immediate_future_video'
VERSION = '0.2.0'
BUCKET = '__OMNI_TV2V_BUCKET__'
RAW_PREFIX = f'raw/taxonomy/{TASK_ID}_{TASK_NAME}_data-pipeline/'
PROMPT = ('Continue the same locomotion episode with the immediately following segment, '
          'preserving the body, camera, background, and temporal continuity.\n')
CONFIG = {
    'episode_observations': 501, 'segments_per_episode': 7,
    'segment_boundaries': 'floor(i * episode_observations / 7), i=0..7',
    'pairing': 'segment k as input, segment k+1 as target; never bridge rejected pairs',
    'max_windows_per_episode': 6, 'native_shape': [64, 64, 3],
    'source_fps': None, 'source_dt_seconds': None, 'source_action_repeat': None,
    'presentation_fps': 10, 'presentation_fps_is_source_time': False,
    'minimum_unique_frames_per_half': 20, 'minimum_mean_absolute_rgb_change': 0.05,
    'target_motion': {
        'minimum_mean_absolute_rgb_change': 0.5,
        'pixel_channel_delta': 12,
        'minimum_changed_pixel_fraction': 0.01,
        'minimum_active_transition_fraction': 0.5,
        'maximum_inactive_run_fraction': 0.2,
    },
    'split_policy': 'preserve publisher train split; never split an episode or level group',
    'dedup_policy': 'identical full episode pixels OR physical observation/action trajectory',
    'window_dedup_policy': 'identical adjacent-segment pair pixels across all subsets',
    'order': 'embodiment lexical, policy lexical, shard lexical, record ordinal, window k',
    'codec': {'encoder': 'libx264', 'crf': 12, 'preset': 'medium', 'pixel_format': 'yuv420p',
              'threads': 1, 'audio': False, 'resize': False, 'frame_interpolation': False},
    'max_source_object_bytes': 100_000_000, 'minimum_free_disk_bytes': 6_000_000_000,
    'maximum_workers': 4,
}

# Complete revised census; exact version and bytes are fixed for reproducible fetch.
INVENTORY_RECORD = {'key': 'raw/taxonomy/Task_496_locomotion_rgb_history_to_immediate_future_video_data-pipeline/_census/4e39afc20a9a678288b570fe290892a5763c4b28d67af79852e1ed2ad9730b1c/inventory.json', 'version_id': 'xkF.T6y0Pc1tt5WQ9povot1fZOK4Ucco', 'sha256': '4e39afc20a9a678288b570fe290892a5763c4b28d67af79852e1ed2ad9730b1c', 'bytes': 457136944}
