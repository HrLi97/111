'''
对选定框内进行obj_detection
'''
def detect_obj_in_hands(frame,model):
    obj_data = model.predict(frame, save=False)
