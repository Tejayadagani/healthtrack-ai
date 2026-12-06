export interface ConditionPrediction {
  name: string;
  confidence: number;
  explanation: string[];
}

export interface AISummary {
  overview: string;
  questions_for_doctor: string[];
  disclaimer: string;
}

export interface PredictResponse {
  conditions: ConditionPrediction[];
  unrecognised: string[];
  negated?: string[];
  ambiguous?: string[];
  urgent: boolean;
  disclaimer: string;
  model_version: string;
  ai_summary?: AISummary | null;
}

export interface SymptomItem {
  id: string;
  display_name: string;
}

export interface SaveResultPayload {
  symptoms_input: string;
  model_version?: string;
}

export interface SavedResult {
  id: number;
  symptoms_input: string;
  conditions: ConditionPrediction[];
  unrecognised: string[];
  urgent: boolean;
  model_version: string;
  created_at: string;
}

export interface HealthStatus {
  status: string;
  model_loaded: boolean;
  model_name: string | null;
  symptom_count: number;
}
