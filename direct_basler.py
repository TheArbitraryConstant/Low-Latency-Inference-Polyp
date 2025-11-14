import pypylon.pylon as pylon
import cv2
import sys
import time
import numpy as np

# Number of images to grab. 0 means unlimited.
COUNT_OF_IMAGES_TO_GRAB = 0

def main():
    try:
        # Before doing anything else, ensure Pylon TlFactory is accessible
        try:
            tl_factory = pylon.TlFactory.GetInstance()
            print("Pylon TlFactory initialized successfully.")
        except Exception as e:
            print(f"Error initializing Pylon TlFactory: {e}. Ensure Basler Pylon SDK is installed and PYLON_ROOT is set correctly.")
            sys.exit(1)

        # Create an instant camera object for the camera device found first.
        camera = pylon.InstantCamera(tl_factory.CreateFirstDevice())

        # Print the model name of the camera.
        print("Using device ", camera.GetDeviceInfo().GetModelName())

        # Open the camera.
        camera.Open()

        # --- Configure Camera Settings (Optional, but good for FPS control) ---
        target_fps = 120.0 # Your desired FPS

        # Try setting AcquisitionFrameRate
        # Using hasattr() and try-except for robustness since IsAvailable/IsWritable are missing
        try:
            if hasattr(camera, 'AcquisitionFrameRate'):
                camera.AcquisitionFrameRate.SetValue(target_fps)
                if hasattr(camera, 'AcquisitionFrameRateEnable'):
                    camera.AcquisitionFrameRateEnable.SetValue(True)
                print(f"Set camera AcquisitionFrameRate to {target_fps} FPS.")
            else:
                print("AcquisitionFrameRate feature not found. Trying AcquisitionFrameRateAbs...")
                # Fallback to AcquisitionFrameRateAbs if AcquisitionFrameRate fails
                if hasattr(camera, 'AcquisitionFrameRateAbs'):
                    camera.AcquisitionFrameRateAbs.SetValue(target_fps)
                    if hasattr(camera, 'AcquisitionFrameRateEnable'):
                        camera.AcquisitionFrameRateEnable.SetValue(True)
                    print(f"Set camera AcquisitionFrameRateAbs to {target_fps} FPS (alternative).")
                else:
                    print("Neither AcquisitionFrameRate nor AcquisitionFrameRateAbs features are found.")
                    print("Please check Pylon Viewer for available frame rate control features (e.g., ExposureTime).")
                    # If direct FPS setting fails, try controlling via ExposureTime
                    if hasattr(camera, 'ExposureTimeAbs'):
                        try:
                            # For 120 FPS, exposure should be < 1/120 = 0.00833s = 8333us
                            camera.ExposureTimeAbs.SetValue(8000.0) # Set exposure to 8000 microseconds
                            print(f"Set ExposureTimeAbs to {camera.ExposureTimeAbs.GetValue()} us to try and achieve higher FPS.")
                        except pylon.RuntimeException as exp_e:
                            print(f"Error setting ExposureTimeAbs: {exp_e}")
                    else:
                        print("ExposureTimeAbs feature not found.")
            
        except pylon.RuntimeException as e:
            print(f"Pylon Runtime Error during frame rate setting attempt: {e}")
        except Exception as e:
            print(f"An unexpected error occurred during frame rate setting attempt: {e}")


        # Configure image resolution (720x540)
        try:
            if hasattr(camera, 'Width'):
                camera.Width.SetValue(720)
                print(f"Set camera width to {camera.Width.GetValue()}.")
            else:
                print("Camera Width feature not found.")
        except pylon.RuntimeException as e:
            print(f"Error setting camera width: {e}")

        try:
            if hasattr(camera, 'Height'):
                camera.Height.SetValue(540)
                print(f"Set camera height to {camera.Height.GetValue()}.")
            else:
                print("Camera Height feature not found.")
        except pylon.RuntimeException as e:
            print(f"Error setting camera height: {e}")
        
        # Configure pixel format for monochrome (Mono8)
        print("Note: This camera is monochrome (black and white).")
        try:
            if hasattr(camera, 'PixelFormat'):
                # Set to Mono8 as confirmed by Pylon Viewer
                camera.PixelFormat.SetValue("Mono8")
                print(f"Set camera PixelFormat to {camera.PixelFormat.GetValue()}.")
            else:
                print("PixelFormat feature not found.")
        except pylon.RuntimeException as e:
            print(f"Error setting PixelFormat to Mono8: {e}. It might not be available or writable.")
        except Exception as e:
            print(f"An unexpected error occurred while setting PixelFormat: {e}")


        # Create an image converter object.
        converter = pylon.ImageFormatConverter()
        # Set converter output to Mono8 for OpenCV (as camera is monochrome)
        converter.OutputPixelFormat = pylon.PixelType_Mono8 # Set to Mono8 for monochrome output
        converter.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned

        # Start grabbing images.
        camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly) 

        # Grab loop
        while camera.IsGrabbing():
            # Wait for an image and retrieve it.
            grabResult = camera.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)

            with grabResult:
                # Check if the image was grabbed successfully.
                if grabResult.GrabSucceeded():
                    # Convert the grabbed image to a format suitable for OpenCV.
                    img = converter.Convert(grabResult).GetArray()

                    # Display the image using OpenCV.
                    # Ensure it's uint8 for display
                    if img.dtype != np.uint8:
                        img = img.astype(np.uint8)

                    cv2.imshow("Basler Camera Feed", img)

                    # Wait for 'q' key press to exit.
                    k = cv2.waitKey(1) & 0xFF
                    if k == ord('q'):
                        print("Quitting Basler Camera Viewer.")
                        break
                else:
                    print("Error: ", grabResult.GetErrorCode(), grabResult.GetErrorDescription())

    except pylon.RuntimeException as e:
        print("Pylon Runtime Error: ", e)
    except Exception as e:
        print("An unexpected error occurred: ", e)
    finally:
        # Ensure the camera is closed and OpenCV windows are destroyed.
        if 'camera' in locals() and camera.IsGrabbing():
            camera.StopGrabbing()
        if 'camera' in locals() and camera.IsOpen():
            camera.Close()
        cv2.destroyAllWindows()
        print("Camera closed and resources released.")

if __name__ == "__main__":
    main()