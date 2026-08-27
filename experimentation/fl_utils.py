import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
import flwr as fl
from typing import Dict, List, Tuple, Optional
from river.drift import PageHinkley, ADWIN

def get_model_parameters(model):
    if hasattr(model, 'coef_'):
        return [model.coef_, model.intercept_]
    else:
        # Initialize if not fitted
        return [np.zeros((1, 13)), np.zeros(1)]  # 13 is num_features, will adjust dynamically if needed

def set_model_params(model, params):
    model.coef_ = params[0]
    model.intercept_ = params[1]
    model.classes_ = np.array([0, 1])
    return model

class FedDriftClient(fl.client.NumPyClient):
    def __init__(self, cid, X_train, y_train, X_val, y_val, detector_type='PH'):
        self.cid = cid
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.model = LogisticRegression(max_iter=1, warm_start=True, solver='saga', random_state=42)
        # Initialize model
        self.model.classes_ = np.array([0, 1])
        self.model.coef_ = np.zeros((1, X_train.shape[1]))
        self.model.intercept_ = np.zeros((1,))
        
        self.detector_type = detector_type
        if detector_type == 'PH':
            self.detector = PageHinkley(threshold=50, delta=0.005)
        elif detector_type == 'ADWIN':
            self.detector = ADWIN(delta=0.002)
        else:
            self.detector = None
            
        self.cumulative_error = 0.0
        self.steps = 0
        self.drift_score = 0.0

    def get_parameters(self, config):
        return get_model_parameters(self.model)

    def set_parameters(self, parameters):
        set_model_params(self.model, parameters)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        
        # Train for a few epochs (simulate with multiple max_iter or just fit since warm_start=True)
        # The writeup says 5 local epochs. Scikit-learn saga solver uses max_iter for epochs.
        self.model.max_iter = 5
        self.model.fit(self.X_train, self.y_train)
        
        # Calculate drift on local validation
        y_val_pred = self.model.predict(self.X_val)
        error_rate = 1.0 - accuracy_score(self.y_val, y_val_pred)
        
        if self.detector:
            self.detector.update(error_rate)
            # Normalised cumulative deviation statistic as drift score
            if self.detector_type == 'PH':
                # The river PageHinkley doesn't expose the statistic directly easily, 
                # we'll approximate drift score based on its sum
                self.drift_score = self.detector.sum / self.detector.threshold if hasattr(self.detector, 'sum') else (1.0 if self.detector.drift_detected else 0.0)
            elif self.detector_type == 'ADWIN':
                self.drift_score = self.detector.estimation if hasattr(self.detector, 'estimation') else (1.0 if self.detector.drift_detected else 0.0)
            
            # Reset if drifted
            if self.detector.drift_detected:
                # river reset logic
                self.detector = PageHinkley(threshold=50, delta=0.005) if self.detector_type == 'PH' else ADWIN(delta=0.002)

        return get_model_parameters(self.model), len(self.X_train), {"drift_score": self.drift_score, "cid": self.cid}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        y_val_pred = self.model.predict(self.X_val)
        y_val_prob = self.model.predict_proba(self.X_val)[:, 1]
        
        loss = 1.0 - accuracy_score(self.y_val, y_val_pred)
        f1 = f1_score(self.y_val, y_val_pred, average='macro')
        
        try:
            auc = roc_auc_score(self.y_val, y_val_prob)
        except ValueError:
            auc = 0.5
            
        return loss, len(self.X_val), {"f1": f1, "auc": auc}


class FedDriftStrategy(fl.server.strategy.FedAvg):
    def __init__(self, aggregation_method='FedDrift', ablation_formula='proposed', **kwargs):
        super().__init__(**kwargs)
        self.aggregation_method = aggregation_method # 'FedAvg', 'Weighted', 'FedDrift'
        self.ablation_formula = ablation_formula
        self.round_history = []

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitRes]],
        failures: List[BaseException],
    ):
        if not results:
            return None, {}

        # Convert results
        weights_results = [
            (fl.common.parameters_to_ndarrays(fit_res.parameters), fit_res.num_examples, fit_res.metrics)
            for _, fit_res in results
        ]

        if self.aggregation_method == 'FedAvg':
            # Standard equal-weight averaging
            # Ignore num_examples, give all 1
            weights = [(w, 1.0) for w, n, m in weights_results]
        
        elif self.aggregation_method == 'Weighted':
            # Weighted by dataset size
            weights = [(w, n) for w, n, m in weights_results]
            
        elif self.aggregation_method == 'FedDrift':
            weights = []
            for w, n, m in weights_results:
                drift_score = m.get("drift_score", 0.0)
                if self.ablation_formula == 'proposed':
                    weight = 1.0 / (1.0 + drift_score)
                elif self.ablation_formula == 'exp':
                    weight = np.exp(-drift_score)
                elif self.ablation_formula == 'hard':
                    weight = 1.0 if drift_score < 0.5 else 0.0 # threshold=0.5
                else:
                    weight = 1.0 / (1.0 + drift_score)
                
                weights.append((w, weight))

        # Aggregate
        weighted_weights = [
            [layer * w for layer in weights_i] for weights_i, w in weights
        ]
        
        total_weight = sum([w for _, w in weights])
        
        if total_weight == 0:
            total_weight = 1e-6
            
        weights_prime: List[np.ndarray] = [
            sum(layer_updates) / total_weight
            for layer_updates in zip(*weighted_weights)
        ]
        
        return fl.common.ndarrays_to_parameters(weights_prime), {}
