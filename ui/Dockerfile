# Dockerfile for Streamlit Application

FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Copy requirements first (for better caching)
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY streamlit_app.py .
COPY promotion_prediction_model.pkl .
COPY label_encoders.pkl .
COPY feature_names.pkl .

# Expose port
EXPOSE 8080

# Set environment variables
ENV PORT=8080

# Create .streamlit directory and config
RUN mkdir -p .streamlit
RUN echo "[server]" > .streamlit/config.toml && \
    echo "port = 8080" >> .streamlit/config.toml && \
    echo "headless = true" >> .streamlit/config.toml && \
    echo "enableCORS = false" >> .streamlit/config.toml && \
    echo "enableXsrfProtection = false" >> .streamlit/config.toml

# Run the application
CMD streamlit run streamlit_app.py --server.port=${PORT} --server.address=0.0.0.0
