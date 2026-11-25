"""Task469 Reference semantics: frame zero only, never future positions."""
TEAM_COLORS={'left':'blue','right':'red',None:'gray'}

def reference_spec(frame_zero_rows):
    seen=set()
    for row in frame_zero_rows:
        team=row.get('team'); role=row.get('role')
        if role in ('player','goalkeeper') and team in ('left','right'): seen.add((role,team))
    if not {('player','left'),('player','right')} <= seen:
        raise ValueError('both outfield teams must be represented in frame zero')
    return {'frame_indices':[0], 'team_colors':TEAM_COLORS.copy(), 'roles':sorted('%s:%s'%x for x in seen), 'contains_future_positions':False}
