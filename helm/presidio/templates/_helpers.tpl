{{- define "ai-guardrails.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "ai-guardrails.labels" -}}
app.kubernetes.io/name: {{ include "ai-guardrails.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end -}}

{{- define "ai-guardrails.secretEnv" -}}
- name: TARGET_LLM_KEY
  valueFrom:
    secretKeyRef:
      name: {{ .Values.existingSecret }}
      key: target-llm-key
{{- end -}}

{{- define "ai-guardrails.gunicorn" -}}
- name: WORKERS
  value: "1"
- name: GUNICORN_CMD_ARGS
  value: "--worker-class=gthread --threads={{ .threads }}"
{{- end -}}

{{- define "ai-guardrails.probes" -}}
startupProbe:
  httpGet:
    path: /health
    port: http
  timeoutSeconds: 3
  periodSeconds: 5
  failureThreshold: 24
readinessProbe:
  httpGet:
    path: /health
    port: http
  timeoutSeconds: 5
  periodSeconds: 10
  failureThreshold: 3
livenessProbe:
  httpGet:
    path: /health
    port: http
  timeoutSeconds: 5
  periodSeconds: 10
  failureThreshold: {{ .livenessFailureThreshold }}
{{- end -}}
