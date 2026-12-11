from flask_wtf import FlaskForm
from wtforms import StringField, FileField, SubmitField, PasswordField, SelectMultipleField, TextAreaField
from wtforms.validators import DataRequired, EqualTo, Length, Optional
from wtforms.widgets import ListWidget, CheckboxInput


class MultiCheckboxField(SelectMultipleField):
    widget = ListWidget(prefix_label=False)
    option_widget = CheckboxInput()


class UploadBookForm(FlaskForm):
    title = StringField('Book Title (Auto-generated if empty)', validators=[Optional()])
    author = StringField('Author (Optional)', validators=[Optional()])
    file = FileField('Book File (TXT/PDF)')
    abstract_text = TextAreaField('Or Paste Text / Abstract')
    summary_types = MultiCheckboxField(
        'Summary Types (Select up to 3)',
        choices=[
            ('short', 'Short'),
            ('detailed', 'Detailed'),
            ('bullets', 'Bullet Points'),
            ('mindmap', 'Mindmap')
        ],
        default=['short', 'detailed', 'bullets']
    )
    submit = SubmitField('Upload Book')

    def validate(self, extra_validators=None):
        is_valid = super().validate(extra_validators=extra_validators)
        if not is_valid:
            return False

        if not self.file.data and not (self.abstract_text.data or '').strip():
            self.file.errors.append('Upload a file or paste abstract text.')
            return False

        if len(self.summary_types.data or []) > 3:
            self.summary_types.errors.append('Select up to 3 summary types.')
            return False

        return True


class RegisterForm(FlaskForm):
    username = StringField('Username', validators=[DataRequired(), Length(min=3, max=80)])
    email = StringField('Email', validators=[DataRequired(), Length(min=5, max=120)])
    password = PasswordField('Password', validators=[DataRequired(), Length(min=6, max=128)])
    confirm_password = PasswordField('Confirm Password', validators=[DataRequired(), EqualTo('password')])
    submit = SubmitField('Create Account')


class LoginForm(FlaskForm):
    email = StringField('Email', validators=[DataRequired()])
    password = PasswordField('Password', validators=[DataRequired()])
    submit = SubmitField('Sign In')
