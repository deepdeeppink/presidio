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
