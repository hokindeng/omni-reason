"""Fail-closed anchors: preserve H optimizer/loss/accumulation computations."""
def replace_once(source,old,new):
    if source.count(old) != 1:
        raise ValueError('H source anchor changed: '+old[:100])
    return source.replace(old,new)


def patch_fit(source):
    source=replace_once(source,'    latest = ckpt_dir / "latest.pt" if ckpt_dir else None',
        '    latest = _base.restore_path()\n    recovery_state = {}')
    source=replace_once(source,'    if resume and latest is not None and latest.exists():',
        '    _base.initialize(locals())\n    if resume and latest is not None and latest.exists():')
    source=replace_once(source,'        ck = torch.load(latest, map_location="cpu", weights_only=True)',
        '        ck = torch.load(latest, map_location="cpu", mmap=True, weights_only=True)\n'
        '        _base.validate_loaded(locals(), ck)')
    source=replace_once(source,'        start_step, nan_skips = ck["step"], ck.get("nan_skips", 0)',
        '        start_step, nan_skips = ck["step"], ck.get("nan_skips", 0)\n'
        '        spike_skips = ck.get("spike_skips", 0)')
    source=replace_once(source,'        log(f"fit: resumed from {latest} at step {start_step}")',
        '        log(f"fit: resumed from {latest} at step {start_step}")\n'
        '        recovery_state = _base.restore_extra(locals(), ck)\n'
        '        del ck\n        _base.collect_garbage()')
    begin='    if resume and latest is not None and latest.exists():\n'
    finish='\n    def save(step: int) -> None:'
    prefix,rest=source.split(begin);body,suffix=rest.split(finish)
    body='\n'.join('        '+line if line else '' for line in body.splitlines())
    source=prefix+begin+'        for _base_wave in _base.restore_waves():\n            if _base_wave:\n'+body+'\n'+finish+suffix
    start='    def save(step: int) -> None:\n'
    end='    # ---- loop ------------------------------------------------------------\n'
    if source.count(start)!=1 or source.count(end)!=1:
        raise ValueError('H checkpoint anchors changed')
    before,rest=source.split(start); _,after=rest.split(end)
    # Legacy error paths must not publish an in-progress state as a complete step.
    source=before+'''    def save(step: int) -> None:
        _base.incomplete_boundary(step)

'''+end+after
    for key in ('consecutive_nan','consecutive_spikes'):
        source=replace_once(source,f'\n    {key} = 0\n',
            f'\n    {key} = recovery_state.get("{key}", 0)\n')
    source=replace_once(source,'        for step in range(start_step, steps):\n',
        '        for step in range(start_step, steps):\n            _base.before(locals())\n')
    source=replace_once(source,'                    batch = next(stream)\n',
        '                    _base.load_start()\n                    batch = next(stream)\n')
    source=replace_once(source,'                _cast_batch_(batch, dtype, device)   # move to device (+cast content)\n',
        '                _base.prepare_batch(batch, text_refiner, dtype, device)\n'
        '                _cast_batch_(batch, dtype, device)   # move to device (+cast content)\n'
        '                _base.load_end()\n')
    source=replace_once(source,'                if text_refiner is not None and _ctx is not None:',
        '                if text_refiner is not None and _ctx is not None and not getattr(batch, "connector_ready", False):')
    source=replace_once(source,'                if not _all_ranks_finite(loss):\n',
        '                if not _all_ranks_finite(loss):\n                    _base.nonfinite_loss(locals())\n')
    source=replace_once(source,'                _prof.mark("text-refiner(cpu)")\n',
        '                _prof.mark("text-refiner(cpu)")\n                _base.observe_training_input(locals())\n')
    source=replace_once(source,'            grad_norm = None\n',
        '            _base.before_clip(locals())\n            grad_norm = None\n')
    source=replace_once(source,'                opt.step()\n',
        '                _base.optimizer_step(locals())\n')
    # Abort a sustained spike storm after advancing the completed-attempt state,
    # never write step=N with the sampler already at N+1.
    start='                if _abort_after is not None and consecutive_spikes >= _abort_after:\n'
    end='            else:\n                consecutive_spikes = 0\n'
    prefix,rest=source.split(start);_,suffix=rest.split(end,1)
    source=prefix+'                _base.spike_abort = (_abort_after is not None and consecutive_spikes >= _abort_after)\n'+end+suffix
    source=replace_once(source,'            sched.step()\n',
        '            sched.step()\n            _base.after_update(locals())\n')
    source=replace_once(source,'''            if cfg.save_every > 0 and (step + 1) % cfg.save_every == 0:
                save(step + 1)
            yield step, step_loss''', '''            _base_stop = _base.boundary(locals())
            yield step, step_loss
            if _base_stop:
                return''')
    source=replace_once(source,'''    if steps > start_step and (cfg.save_every <= 0 or steps % cfg.save_every != 0):
        save(steps)''',
        '    # Final checkpoint was acknowledged at the completed-attempt boundary.')
    return source


def patch_training_step(source):
    source=replace_once(source,'    target_len = int(denoise_mask[0].sum().item())',
        '    target_len = _base.target_lengths(denoise_mask)')
    # None preserves exact native CFG; an explicitly configured empty prompt uses
    # the cached frozen connector and expands across the actual microbatch size.
    return replace_once(source,'''    if context is not None and text_dropout_p > 0.0:
        if torch.rand((), generator=generator, device=x0.device) < text_dropout_p:
            context = context_mask = None''', '''    _base_dropped = False
    if context is not None and text_dropout_p > 0.0:
        _base_dropped = bool(torch.rand((), generator=generator, device=x0.device) < text_dropout_p)
        if _base_dropped:
            context, context_mask = _base.dropped_context(context)
    _base.observe_context(_base_dropped, context is not None)''')

