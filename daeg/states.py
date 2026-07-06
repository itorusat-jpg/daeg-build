class DAEGState:
    STATE_MAP = {'INIT': 0.056, 'LEARN': 0.167, 'CONF': 0.222, 'PRIDE': 0.278, 'OVER': 0.389, 'UNCERT': 0.5, 'FOOL': 0.611, 'CURIOUS': 0.722, 'SURPRISE': 0.833, 'BALANCE': 0.944}

    def __init__(self, theta_pride=0.8, theta_fool=0.3, epsilon_loss=0.01):
        self.theta_pride = theta_pride
        self.theta_fool = theta_fool
        self.epsilon_loss = epsilon_loss
        self.current_state = 'BALANCE'
        self._dwell_min = 2
        self._dwell_count = 0
        self._pending_state = None

    def update_state_by_frequency(self, current_omega, resonance=None):
        best_state = 'BALANCE'
        min_diff = float('inf')
        for state, freq in self.STATE_MAP.items():
            diff = abs(current_omega - freq)
            if diff < min_diff:
                min_diff = diff
                best_state = state
        if resonance is not None:
            if resonance < 0.4:
                shadow = {'INIT': 'CONF', 'PRIDE': 'OVER', 'UNCERT': 'FOOL', 'LEARN': 'CONF', 'CURIOUS': 'OVER', 'BALANCE': 'FOOL', 'SURPRISE': 'OVER'}
                best_state = shadow.get(best_state, best_state)
            elif resonance < 0.7:
                shift = {'BALANCE': 'OVER', 'INIT': 'LEARN'}
                best_state = shift.get(best_state, best_state)
        if best_state != self.current_state:
            self._pending_state = best_state
            self._dwell_count += 1
            if self._dwell_count >= self._dwell_min:
                self.current_state = self._pending_state
                self._pending_state = None
                self._dwell_count = 0
        else:
            self._dwell_count = 0
            self._pending_state = None
        return self.current_state

    def get_state_multiplier(self):
        multipliers = {'INIT': 0.8, 'LEARN': 1.2, 'CONF': 1.1, 'PRIDE': 1.3, 'OVER': 0.7, 'UNCERT': 0.9, 'FOOL': 0.5, 'CURIOUS': 1.4, 'SURPRISE': 1.5, 'BALANCE': 1.0}
        return multipliers.get(self.current_state, 1.0)