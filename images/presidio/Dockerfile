FROM ghcr.io/data-privacy-stack/presidio-analyzer:2.2.366

USER root
COPY extensions/remote_ner_recognizer.py /app/presidio_analyzer/predefined_recognizers/remote_ner_recognizer.py
RUN echo "from .remote_ner_recognizer import RemoteNerRecognizer" >> /app/presidio_analyzer/predefined_recognizers/__init__.py
USER 1001
