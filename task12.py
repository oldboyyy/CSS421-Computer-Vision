# Key 'n' - To update the segmentation
# Key 'r' - To reset the setup
# Key 'o' - To change the background to an ocean image (Unique Feature)
# Key 'b' - Toggle Background Blur / Bokeh effect (Unique Feature)


from __future__ import print_function
import numpy as np
import cv2 as cv
import sys

class App():
    BLUE =[255,0,0]       
    RED = [0,0,255]        
    GREEN = [0,255,0]       
    BLACK =[0,0,0]         
    WHITE = [255,255,255]   

    DRAW_BG = {'color' : BLACK, 'val' : 0}
    DRAW_FG = {'color' : WHITE, 'val' : 1}
    DRAW_PR_BG = {'color' : RED, 'val' : 2}
    DRAW_PR_FG = {'color' : GREEN, 'val' : 3}

    rect = (0,0,1,1)
    drawing = False     
    rectangle = False  
    rect_over = False     
    rect_or_mask = 100    
    value = DRAW_FG       
    thickness = 3
    blur_bg = False      

    def onmouse(self, event, x, y, flags, param):
        
        if event == cv.EVENT_RBUTTONDOWN:
            self.rectangle = True
            self.ix, self.iy = x,y

        elif event == cv.EVENT_MOUSEMOVE:
            if self.rectangle == True:
                self.img = self.img2.copy()
                cv.rectangle(self.img, (self.ix, self.iy), (x, y), self.BLUE, 2)
                self.rect = (min(self.ix, x), min(self.iy, y), abs(self.ix - x), abs(self.iy - y))
                self.rect_or_mask = 0

           
            elif self.drawing == True:
                cv.circle(self.img, (x, y), self.thickness, self.value['color'], -1)
                cv.circle(self.mask, (x, y), self.thickness, self.value['val'], -1)

        elif event == cv.EVENT_RBUTTONUP:
            self.rectangle = False
            self.rect_over = True
            cv.rectangle(self.img, (self.ix, self.iy), (x, y), self.BLUE, 2)
            self.rect = (min(self.ix, x), min(self.iy, y), abs(self.ix - x), abs(self.iy - y))
            self.rect_or_mask = 0
            print(" Now press the key 'n' a few times until no further change \n")

        elif event == cv.EVENT_LBUTTONDOWN:
            if self.rect_over == False:
                print("first draw rectangle \n")
            else:
                self.drawing = True
                cv.circle(self.img, (x,y), self.thickness, self.value['color'], -1)
                cv.circle(self.mask, (x,y), self.thickness, self.value['val'], -1)

        elif event == cv.EVENT_LBUTTONUP:
            if self.drawing == True:
                self.drawing = False
                cv.circle(self.img, (x, y), self.thickness, self.value['color'], -1)
                cv.circle(self.mask, (x, y), self.thickness, self.value['val'], -1)

    def run(self):
        if len(sys.argv) == 2:
            filename = sys.argv[1] 
        else:
            print("No input image given, so loading default image, exampleCV.jpg \n")
            print("Correct Usage: python grabcut.py <filename> \n")
            filename = 'exampleCV.jpg'

        self.img = cv.imread(cv.samples.findFile(filename, required=False))
        if self.img is None:
            self.img = cv.imread(filename)
            if self.img is None:
                print(f"Failed to load image: {filename}")
                sys.exit(1)
                
        self.img2 = self.img.copy()    
        self.bg = cv.imread("ocean.jpg")
        if self.bg is not None:
            self.bg = cv.resize(self.bg, (self.img.shape[1], self.img.shape[0]))                         
        self.mask = np.zeros(self.img.shape[:2], dtype = np.uint8) 
        self.output = np.zeros(self.img.shape, np.uint8)          
        cv.namedWindow('output')
        cv.namedWindow('input')
        cv.namedWindow('ocean_output')
        cv.setMouseCallback('input', self.onmouse)
        cv.moveWindow('input', self.img.shape[1]+10,90)

        print(" Instructions: \n")
        print(" Draw a rectangle around the object using right mouse button \n")

        while(1):
            cv.imshow('output', self.output)
            cv.imshow('input', self.img)
            k = cv.waitKey(1)

            if k == 27:      
                break
            elif k == ord('b'): 
                self.blur_bg = not self.blur_bg
                print(f" Background blur (Bokeh effect) set to: {self.blur_bg} \n")
            
            elif k == ord('o'):
                print(" showing ocean background version \n")

                mask2 = np.where((self.mask==1) + (self.mask==3),255,0).astype('uint8')

                fg = cv.bitwise_and(self.img2,self.img2,mask=mask2)

                if self.bg is not None:
                    bg_mask = cv.bitwise_not(mask2)
                    bg = cv.bitwise_and(self.bg,self.bg,mask=bg_mask)
                    ocean_result = cv.add(fg,bg)

                    cv.imshow("ocean_output", ocean_result)
            elif k == ord('r'): 
                print("resetting \n")
                self.rect = (0,0,1,1)
                self.drawing = False
                self.rectangle = False
                self.rect_or_mask = 100
                self.rect_over = False
                self.value = self.DRAW_FG
                self.img = self.img2.copy()
                self.mask = np.zeros(self.img.shape[:2], dtype = np.uint8) 
                self.output = np.zeros(self.img.shape, np.uint8)           
            elif k == ord('n'):
                print(" Running GrabCut segmentation... Press 'n' again to refine the result.\n")
                try:
                    bgdmodel = np.zeros((1, 65), np.float64)
                    fgdmodel = np.zeros((1, 65), np.float64)
                    if (self.rect_or_mask == 0):         
                        cv.grabCut(self.img2, self.mask, self.rect, bgdmodel, fgdmodel, 1, cv.GC_INIT_WITH_RECT)
                        self.rect_or_mask = 1
                    elif (self.rect_or_mask == 1):      
                        cv.grabCut(self.img2, self.mask, self.rect, bgdmodel, fgdmodel, 1, cv.GC_INIT_WITH_MASK)
                except:
                    import traceback
                    traceback.print_exc()

            mask2 = np.where((self.mask==1) + (self.mask==3), 255, 0).astype('uint8')
            fg_extracted = cv.bitwise_and(self.img2, self.img2, mask=mask2)
            
            if self.blur_bg:
                blurred = cv.GaussianBlur(self.img2, (31, 31), 0)
                bg_mask = cv.bitwise_not(mask2)
                bg_extracted = cv.bitwise_and(blurred, blurred, mask=bg_mask)
                self.output = cv.add(fg_extracted, bg_extracted)
            else:
                self.output = fg_extracted

        print('Done')


if __name__ == '__main__':
    print(__doc__)
    App().run()
    cv.destroyAllWindows()