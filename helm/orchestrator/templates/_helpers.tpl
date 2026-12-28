{{- define "ai-guardrails.resourceName" -}}
{{- $suffix := .Values.instanceName -}}
{{- if not (kindIs "string" $suffix) -}}
  {{- fail "instanceName must be a string" -}}
{{- end -}}
{{- if $suffix -}}
  {{- if not (regexMatch "^[a-z0-9]([-a-z0-9]*[a-z0-9])?$" $suffix) -}}
    {{- fail "instanceName must contain lowercase letters, digits or internal hyphens" -}}
  {{- end -}}
  {{- $name := printf "guardrails-orchestrator-%s" $suffix -}}
  {{- if gt (len $name) 63 -}}
    {{- fail "instanceName makes the service name longer than 63 characters" -}}
  {{- end -}}
  {{- $name -}}
{{- else -}}
guardrails-orchestrator
{{- end -}}
{{- end -}}

{{- define "ai-guardrails.name" -}}
{{- if .Values.instanceName -}}
{{- include "ai-guardrails.resourceName" . -}}
{{- else -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}

{{- define "ai-guardrails.selector" -}}
app.kubernetes.io/name: {{ include "ai-guardrails.name" . | quote }}
app.kubernetes.io/component: orchestrator
{{- end -}}

{{- define "ai-guardrails.labels" -}}
app.kubernetes.io/name: {{ include "ai-guardrails.name" . | quote }}
app.kubernetes.io/instance: {{ .Release.Name | quote }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end -}}
