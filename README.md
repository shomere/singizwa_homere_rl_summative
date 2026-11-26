### Stepper Widget Demo 

## Description

This project demonstrates the use of stepper flutter widget, through a simple user registration process. The app shows how the work that can be done consecutively on one or many pages can be arranged in steps for example; Step1 > step2 >step3 and so on...

This improves user-experience and the form easily completed.

## Demo Use case

 Tthis is a multi-step user Registration, where every step collects the specific user information before continuing or moving to the next step.

 ## How To Run
1. Clone The Github Repository
 Repository link:
   https://github.com/shomere/stepper_widget

2. Navigate into the project folder
3.Run:
    flutter pub get 
    flutter run

### Demonstrated Properties

## 1. currentStep
    .Controls which step is currently active
    .Default value is 0
    .Used to manage navigation between steps

## 2. type
    Defines the layout of the Stepper
    Options:
        .StepperType.vertical (default)
        .StepperType.horizontal
        .Changes how steps are displayed on the screen

## 3. isActive
    .Determines whether a step is highlighted
    .Helps indicate progress visually
    .Set using conditions like currentStep >= index

### Screenshots
1 /home/singizwa/AndroidStudioProjects/stepper_widget/linux/Screenshot from 2026-03-17 16-58-25.png
2./home/singizwa/AndroidStudioProjects/stepper_widget/lib/Screenshot from 2026-03-17 17-14-16.png

### Notes
This project was the about the Widget Presentation Assignment.
