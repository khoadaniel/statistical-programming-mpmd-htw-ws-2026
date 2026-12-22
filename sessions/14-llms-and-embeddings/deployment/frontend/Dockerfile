# frontend/Dockerfile: the recipe for the front-end image (one web page, served by nginx).
# Where it fits: docker-compose.yml builds this image for the service "frontend" and publishes it on port 3003.
# The build context is the frontend folder, so the paths below start there.

# FROM: the official nginx image, the current stable version 1.30.9, on Alpine (a very small Linux).
# nginx is a web server: it sends files to the browser and can pass requests on to another server (a proxy).
FROM nginx:1.30.9-alpine

# Replace nginx's default site settings with ours: serve the page, and pass /api/ requests to the back end.
COPY nginx.conf /etc/nginx/conf.d/default.conf

# Copy the three files of the page into the folder that nginx serves to the browser.
COPY index.html style.css app.js /usr/share/nginx/html/

# No CMD: the nginx image already has one, which starts nginx when the container starts. nginx listens on port 3003 (see nginx.conf).
