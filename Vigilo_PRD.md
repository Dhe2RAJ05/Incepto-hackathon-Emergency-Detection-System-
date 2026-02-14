# Product Requirements Document: Vigilo

## 1. Introduction

**Product Name:** Vigilo

**Vision:** To create a safer environment through proactive, real-time threat detection. Vigilo is an AI-powered surveillance platform that automatically identifies and alerts users to critical events such as accidents, fire hazards, and acts of violence, enabling faster response times and enhancing security.

## 2. Target Audience

*   **Public Sector:** Law enforcement, city surveillance operations, public transportation authorities.
*   **Private Enterprises:** Corporate campuses, retail stores, shopping malls, and event venues requiring security monitoring.
*   **Industrial Sector:** Factories, warehouses, and construction sites for monitoring workplace accidents and safety compliance.
*   **Residential Communities:** Gated communities and large apartment complexes for resident safety.

## 3. Core Features

*   **Accident Detection:** Identifies vehicular accidents on roads and physical accidents (e.g., falls) in workplace environments from live video feeds.
*   **Fire Hazard Detection:** Detects visual indicators of smoke and fire, enabling early warnings before a fire escalates.
*   **Violence Detection:** Recognizes patterns of movement associated with physical altercations, brawls, and other violent incidents.
*   **Real-time Alerting System:** Immediately dispatches multi-channel notifications (Email, SMS, Push) to designated personnel or monitoring stations upon event detection.
*   **Centralized Dashboard:** A web-based interface for viewing live camera feeds, managing event logs, reviewing incident clips, and configuring the system.

## 4. Functional Requirements

### 4.1. Accident Detection Module
*   **FR1.1:** The system must process real-time video streams from IP cameras.
*   **FR1.2:** It shall utilize a machine learning model to accurately identify traffic collisions and workplace accidents (e.g., person falling).
*   **FR1.3:** Upon detection, the system must log the event with an "Accident" classification, timestamp, location, and associated camera ID.

### 4.2. Fire Hazard Detection Module
*   **FR2.1:** The system must analyze video for visual signatures of smoke and flames.
*   **FR2.2:** The detection algorithm should be sensitive enough to identify nascent fires.
*   **FR2.3:** Upon detection, the system must log the event with a "Fire Hazard" classification.

### 4.3. Violence Detection Module
*   **FR3.1:** The system must analyze video for human movements and interactions indicative of physical violence.
*   **FR3.2:** Upon detection, the system must log the event with a "Violence" classification.

### 4.4. Alerting & Notification System
*   **FR4.1:** The system shall trigger an alert within seconds of a confirmed detection.
*   **FR4.2:** Alerts must include the event type, a snapshot image, and a 10-second video clip of the incident.
*   **FR4.3:** Users shall be able to configure alert recipients and preferred notification channels (SMS, Email, Push Notification).

### 4.5. Dashboard
*   **FR5.1:** The dashboard must require secure user authentication.
*   **FR5.2:** It shall provide a gallery view of all connected live camera feeds.
*   **FR5.3:** An event log shall be available, with capabilities to filter and search by event type, date, and camera.
*   **FR5.4:** Users must be able to view, download, and archive video clips of detected events.

## 5. Non-Functional Requirements

*   **Performance:**
    *   **NFR1.1:** End-to-end detection and alert generation latency must be under 8 seconds.
*   **Accuracy:**
    *   **NFR2.1:** All detection models must achieve a minimum of 90% precision and recall on benchmark datasets.
    *   **NFR2.2:** The false positive rate for any event type should not exceed 5%.
*   **Reliability:**
    *   **NFR3.1:** The system must achieve 99.9% uptime.
*   **Scalability:**
    *   **NFR4.1:** The system architecture must be modular, allowing for the addition of more cameras and processing units without a degradation in performance.
*   **Security:**
    *   **NFR5.1:** All data, including video streams and user data, must be encrypted both in transit and at rest.

## 6. Success Metrics

*   **Key Performance Indicators (KPIs):**
    *   Average time-to-alert.
    *   Detection accuracy rate (Precision/Recall).
    *   Reduction in incident response time for pilot customers.
*   **Business Metrics:**
    *   Number of active deployments.
    *   Monthly Recurring Revenue (MRR).
    *   Customer Acquisition Cost (CAC) and Customer Lifetime Value (LTV).

## 7. Future Scope

*   **Audio-based Threat Detection:** Incorporate analysis of audio feeds to detect gunshots, screams, or breaking glass.
*   **Mobile Application:** A native mobile app for administrators to receive alerts and view feeds on the go.
*   **Advanced Analytics:** Introduce features like anomaly detection, behavioral analysis, and generating security heatmaps.
*   **VMS Integration:** Provide seamless integration with existing third-party Video Management Systems.
