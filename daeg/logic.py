import numpy as np
PHI = (1 + np.sqrt(5)) / 2
PHI_INV = PHI - 1

class Proposition:

    def __init__(self, name, index):
        self.name = name
        self.index = index
        self._negation = None

    def __neg__(self):
        if self._negation is None:
            self._negation = Proposition(f'not_{self.name}', self.index)
            self._negation._negation = self
        return self._negation

    def __repr__(self):
        return self.name

class PhiLogic:

    def __init__(self, max_depth=3):
        self.max_depth = max_depth
        self.propositions = {}
        self.knowledge_base = []
        self.epsilon = 0.01

    def prop(self, name):
        if name not in self.propositions:
            idx = len(self.propositions) + 1
            self.propositions[name] = Proposition(name, idx)
        return self.propositions[name]

    def _fib(self, n):
        a, b = (0, 1)
        for _ in range(n):
            a, b = (b, a + b)
        return a

    def kappa(self, prop, depth=None):
        if depth is None:
            depth = self.max_depth
        i = prop.index
        is_negated = prop.name.startswith('not_')
        if is_negated:
            pos_val = self._fib(2 * i)
            neg_val = self._fib(2 * i - 1)
        else:
            pos_val = self._fib(2 * i - 1)
            neg_val = self._fib(2 * i)
        for _ in range(depth):
            new_pos = pos_val + neg_val * PHI_INV
            new_neg = neg_val + pos_val * PHI_INV
            pos_val, neg_val = (new_pos, new_neg)
        return pos_val

    def add_knowledge(self, premises, conclusions):
        self.knowledge_base.append({'p': premises, 'c': conclusions})

    def get_compatibility(self, query_premises, query_conclusions):
        total_p = sum((self.kappa(p) for p in query_premises))
        total_c = sum((self.kappa(c) for c in query_conclusions))
        ideal = PHI * total_c
        diff = abs(total_p - ideal)
        compatibility = 1.0 / (1.0 + diff)
        return compatibility

    def get_dynamic_compatibility(self, loss_delta, conf_delta, rhythm):
        loss_abs = abs(loss_delta)
        if loss_abs < 0.01:
            p_idx = 1
        elif loss_abs < 0.05:
            p_idx = 2
        elif loss_abs < 0.2:
            p_idx = 3
        else:
            p_idx = 4
        conf_abs = abs(conf_delta)
        if conf_abs < 0.02:
            q_idx = 1
        elif conf_abs < 0.08:
            q_idx = 2
        elif conf_abs < 0.2:
            q_idx = 3
        else:
            q_idx = 4
        if rhythm > 0.7 and p_idx > 1:
            p_idx -= 1
        p_transient = Proposition(f'signal_{p_idx}', p_idx)
        q_transient = Proposition(f'knowledge_{q_idx}', q_idx)
        total_p = self.kappa(p_transient)
        total_q = self.kappa(q_transient)
        ideal = PHI * total_q
        diff = abs(total_p - ideal)
        return 1.0 / (1.0 + diff)