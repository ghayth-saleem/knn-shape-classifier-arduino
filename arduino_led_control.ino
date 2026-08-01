/*
  استقبال أمر سيريال من بايثون وتشغيل الليد المناسب
  ==================================================
  'S' -> مربع  -> ضو أخضر يشتغل
  'C' -> دائرة -> ضو أصفر يشتغل

  وصل:
  - الليد الأخضر: الرجل الطويلة على Pin 8 (عبر مقاومة ~220 أوم) والقصيرة على GND
  - الليد الأصفر: الرجل الطويلة على Pin 9 (عبر مقاومة ~220 أوم) والقصيرة على GND
*/

const int GREEN_LED_PIN = 8;
const int YELLOW_LED_PIN = 9;

void setup() {
  pinMode(GREEN_LED_PIN, OUTPUT);
  pinMode(YELLOW_LED_PIN, OUTPUT);

  Serial.begin(9600);

  digitalWrite(GREEN_LED_PIN, LOW);
  digitalWrite(YELLOW_LED_PIN, LOW);
}

void loop() {
  if (Serial.available() > 0) {
    char command = Serial.read();

    if (command == 'S') {          // مربع
      digitalWrite(GREEN_LED_PIN, HIGH);
      digitalWrite(YELLOW_LED_PIN, LOW);
    }
    else if (command == 'C') {     // دائرة
      digitalWrite(YELLOW_LED_PIN, HIGH);
      digitalWrite(GREEN_LED_PIN, LOW);
    }
  }
}
