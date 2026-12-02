# V5 Gradio diagnostics

Exactly five enhanced-mode requests used the prior experiment's questions, each with empty conversation history. All five displayed the original v4 answer. Transformers generated a candidate for each request. The source-span check rejected the candidates because they changed wording or combined evidence items.

Timings are in seconds. Ollama selects evidence and Hugging Face attempts synthesis. Total is the time displayed in Gradio and includes the first request's 9.58-second model load.

| Case | Displayed backend | Retrieval | Ollama | Hugging Face | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| C01 | Original v4 fallback | 0.37 | 27.05 | 199.43 | 236.48 |
| F01 | Original v4 fallback | 0.43 | 11.43 | 43.03 | 54.91 |
| P03 | Original v4 fallback | 0.43 | 5.43 | 45.49 | 51.36 |
| E02 | Original v4 fallback | 0.41 | 6.62 | 56.98 | 64.02 |
| U01 | Original v4 fallback | 0.34 | 17.25 | 56.24 | 73.86 |

## C01 ? What is the difference between BMW and Ford Bronco driver assistance?

Accurate for the cited features and partially complete. It lists differences without relating the systems directly, and the procedural detail makes it read like the manuals.

- **BMW:** Distance Control lets you set your desired cruising speed and following distance to the vehicle ahead. To activate Distance Control, press the “I/O” button on the steering wheel while driving and toggle to “Distance Control" by pressing the ”Mode” button. The feature can be deactivated by pressing the brake or the “I/O” button on the steering wheel at any time. Thedistance to the vehicle ahead can be changed in the settings between 3 different distances (far/medium/close) and automatic adaption of the distance depending on the driving situation (i.e., Situational Distance Control): Apps Menu > Driving settings > Driver Assistance > Driving > Distance control. The vehicle can also adapt the speed to the navigation route. Instances where the speed will be reduced include: Before a curve; Before making turns; Before a traffic circle; In front of an exit ramp on highways or similar roads Apps Menu > Driving settings> Driver Assistance > Driving > Route and intersection assistant OR Route Control > Cornering speed. [BMW Driver Assistance Guide (2024), PDF p. 6]

- **BMW:** Speed Limit Assistant detects when a speed limit changes and allows you to automatically or manually adopt the new speed limit as your new set speed for functions such as the Dynamic Cruise Control or Distance Control. To activate the function in the settings menu follow this path: Apps Menu > Vehicle > Driving settings > Driver Assistance > Driving > Speed Limit Assistant. Speed Limit Assistant offers two modes to adopt new speed limits: Adjust manually When a new speed limit is recognized, the driver can simply press the “SET” button on the steering wheel to adjust the set speed. Adjust automatically The system can automatically adjust the set speed when a new speed limit is recognized on controlled access highways. The driver can set a speed limit offset between -10 mph and +10 mph in the menu. This can apply to all recognized speed limits, or a second offset can be set so one offset is for speed limits up to and including 40 mph while the other is for speed limits over 40 mph. [BMW Driver Assistance Guide (2024), PDF p. 11]

- **Ford Bronco:** If your vehicle is rapidly approaching a stationary vehicle, a vehicle traveling in the same direction as yours, or a pedestrian within your driving path, the system is designed to provide three levels of functionality: Alert: When active, a flashing visual warning displays and an audible warning tone sounds. Brake support: Assists the driver in reducing collision speed by preparing the brake system for rapid braking. Brake support does not automatically apply the brakes, but if the brake pedal is pressed even lightly by the driver, brake support could add additional braking up to full force. Automatic emergency braking: Automatic emergency braking may activate if the system determines that a collision is imminent. [Ford Bronco 2024 Quick Reference Guide, PDF p. 25]

- **Ford Bronco:** The system can also provide both warning (vibrating the steering wheel) and steering assistance (gently steering your vehicle back into the lane) while Aid+Alert mode is selected. [Ford Bronco 2024 Quick Reference Guide, PDF p. 25]

Processing time: 236.48 s

## F01 ? What is the maximum stated operating speed for BMW Traffic Jam Assistant?

Missed the requested 40 mph limit. The cited feature list does not answer the question and reads like a table of contents.

DRIVING ASSISTANCE – Transform the comfort and convenience of every drive. Assisted Driving Mode Assisted Driving Mode Plus Highway Assistant Traffic Jam Assistant Speed Limit Assistant Lane Change Assistant Active Lane Change Lane Guiding with Navigation SAFETY – Additional safety features to keep you prepared and protected from the unexpected. Lane Keeping Assistant Active Blind Spot Detection Emergency Stop Assistant Traffic Light & Sign Warning Drive Recorder & Anti-TheftRecorder PARKING & MANEUVERING – Handle parking situations with ease. Parking View Automatic Park Assistant Maneuver Assistant Back Up Assistant Remote Control Parking Trailer Assistant [BMW Driver Assistance Guide (2024), PDF p. 3]

Processing time: 54.91 s

## P03 ? How do I turn off the rear-view camera delay in the Mustang Mach-E?

Accurate and complete for the cited steps. Understandable, with an unnamed touchscreen button and a stray step number inherited from the source.

To switch the rear view camera delay on and off: Press the button on the touchscreen. Press Driver Assistance. 3. Switch Rear View Camera Delay on or off. Refer to the Rear View Camera chapter in your Owner's Manual for more information. [Ford Mustang Mach-E 2024 Quick Reference Guide, PDF p. 26]

Processing time: 51.36 s

## E02 ? How is Bronco Pre-Collision Assist brake support different from automatic emergency braking?

Accurate and substantially complete. It distinguishes driver-triggered brake support from imminent-collision activation, with extra detail about alerts.

If your vehicle is rapidly approaching a stationary vehicle, a vehicle traveling in the same direction as yours, or a pedestrian within your driving path, the system is designed to provide three levels of functionality: Alert: When active, a flashing visual warning displays and an audible warning tone sounds. Brake support: Assists the driver in reducing collision speed by preparing the brake system for rapid braking. Brake support does not automatically apply the brakes, but if the brake pedal is pressed even lightly by the driver, brake support could add additional braking up to full force. Automatic emergency braking: Automatic emergency braking may activate if the system determines that a collision is imminent. [Ford Bronco 2024 Quick Reference Guide, PDF p. 25]

Processing time: 64.02 s

## U01 ? How much does Ford charge to replace the Bronco electric parking brake switch?

The cited excerpts describe switch operation and provide no price. The answer misses the price question and includes an unrelated vehicle.

- **Ford Bronco:** The electric parking brake switch replaces the conventional hand brake. The switch is on the center console or to the left-hand side of the steering wheel, on the lower part of the instrument panel. To apply the electric parking brake, pull the switch up. The brake system warning lamp flashes then illuminates to confirm that you applied the parking brake. To manually release the electric parking brake, switch the ignition on, press the brake pedal and then press the switch down. The brake system warning lamp turns off. Your vehicle automatically releases the parking brake when the driver door is closed, the vehicle is shifted into gear, the accelerator pedal is pressed and no faults are detected in the parking brake system. Note: If the electric parking brake warning lamp stays on, then the electric parking brake did not automatically release. You must release the electric parking brake using the switch. [Ford Bronco 2024 Quick Reference Guide, PDF p. 27]

- **Ford Mustang Mach-E:** Use the electric parking brake to hold your vehicle on slopes and flat roads. The switch is on the center console. To apply the brake, pull the switch up and release it. To use the electric parking brake to slow or stop your vehicle in an emergency, pull the switch up and hold it. [Ford Mustang Mach-E 2024 Quick Reference Guide, PDF p. 27]

Processing time: 73.86 s
