FROM ghcr.io/data-privacy-stack/presidio-analyzer:2.2.366

USER root
RUN pip install --no-cache-dir "langextract>=1.0.0,<2.0.0" "openai>=1.50.0,<3.0.0" "more-itertools>=10.0.0,<12.0.0" "jinja2>=3.0.0,<4.0.0"
COPY extensions/remote_ner_recognizer.py /app/presidio_analyzer/predefined_recognizers/remote_ner_recognizer.py
RUN echo "from .remote_ner_recognizer import RemoteNerRecognizer" >> /app/presidio_analyzer/predefined_recognizers/__init__.py
USER 1001
